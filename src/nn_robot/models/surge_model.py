"""Модели v3 волны P2 плана SURGE-1H (PLAN-20261224v, AMEND-4, пре-рег T-20261224-84).

Три компоненты стека на рабочем наборе 70 фич (base 62 + cal 8; micro/cross
ИСКЛЮЧЕНЫ, ADR-0053) + детерминированный constrained-стек:

1. **tuned GBDT L2-rank** (``select_gbdt_hyperparams`` /
   ``fit_predict_gbdt_rank_v3``) — XGBoost ``rank:pairwise``, ``tree_method='hist'``
   GPU fail-fast (тот же движок, что P1).  Гиперпараметры (max_depth,
   learning_rate, min_child_weight, n_estimators <= 400) выбираются ОДИН раз
   детерминированным вложенным протоколом на train-части внешнего fold 1
   (внутренние purged-срезы по T: 80/20 + purge/embargo в слотах; отбор по
   внутреннему перслот-ранговому IC), затем замораживаются на все внешние
   фолды и все 5 сидов ``SEEDS_GBDT`` (OOF = mean).  subsample/colsample
   зафиксированы 0.8 (заморозка B1).
2. **MLP rank** (``select_mlp_hyperparams`` / ``fit_predict_mlp_rank``) —
   детерминированный torch-ранкер (``deterministic_torch`` + fp32,
   без AMP/без RNG, кроме seeded-перетасовки батчей), pairwise-CE по слоту
   (rank_head='pairwise' мотив ``hh_n1_multitask``), slot-aligned батчи, фикс.
   число эпоф (OOF честный), 5 сидов ``SEEDS_MLP`` -> OOF mean.  Вход уже
   imputed+z (standardize=True) — путь NN; модели сами не impute'ят.
3. **constrained-стек** (``stack_simplex_weights`` / ``apply_stack_score``) —
   выпуклая комбинация T-корректированных OOF-скор-матриц компонент {GBDT, MLP}
   с ограничением симплекса ``w >= 0, sum(w) = 1`` (детерминированный
   проективный градиент, мотив ``ensemble_v4``); веса подбираются по общим
   финитным ячейкам OOF (никогда не касаясь внешнего eval) и замораживаются.

Гарантии: детерминизм (без глобального RNG, кроме seeded-перетасовки MLP);
no-lookahead (вложенный выбор ТОЛЬКО на train; ``val`` в выбор не используется);
GPU fail-fast (device='gpu' без CUDA -> RuntimeError, нет тихого CPU);
``test`` не читается (читает харнесс, n_test=0).
"""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nn_robot.models.hh_b1_gbdr_rank import (
    COLSAMPLE,
    SUBSAMPLE,
    build_rank_groups,
    fit_lambdarank_xgb,
)
from nn_robot.models.hh_n1_multitask import (
    _epoch_blocks,
    _slot_batches,
    torch_device,
)
from nn_robot.models.tcn_v3 import (
    cuda_available_torch,
    deterministic_torch,
)

# ---------------------------------------------------------------------------
# frozen константы (пре-рег; не тюнятся)
# ---------------------------------------------------------------------------

SEEDS_GBDT = (0, 1, 2, 3, 4)          # 5 сидов GBDT-ансамбля (OOF = mean)
SEEDS_MLP = (7, 11, 15, 19, 23)       # 5 сидов MLP-ансамбля (аналог SEEDS_N1)

MIN_NAMES = 20                        # min_names для перслот-рангового IC (канон P0)
MLP_HIDDEN = 128                      # ширина скрытого слоя rank-MLP
MLP_BATCH = 4096                      # rows на slot-aligned батч
MLP_WD = 1e-5                         # weight decay rank-MLP
MIN_TRAIN_MLP = 64                    # минимум финитных train-строк (как N1)

INNER_TRAIN_FRAC = 0.80               # вложенные срезы: 80/20 по T
INNER_PURGE_SLOTS = 8                 # purge в слотах (1 own-бар на имя на слот)
INNER_EMBARGO_SLOTS = 24              # embargo в слотах (H24 margin, мотив cv_folds)

DEFAULT_GBDT_GRID: dict[str, list] = {
    "max_depth": [4, 6],
    "learning_rate": [0.03, 0.05],
    "min_child_weight": [50, 200],
    "n_estimators": [200],            # <= 400; фиксируется для честного OOF
}
DEFAULT_MLP_GRID: dict[str, list] = {
    "n_epochs": [4, 8],
    "lr": [1e-3, 3e-4],
    "dropout": [0.0, 0.1],
}


# ---------------------------------------------------------------------------
# pure helpers (z-score, перслот-ранговый IC, вложенный purged-сплит)
# ---------------------------------------------------------------------------

def zscore_finite(v: Sequence[float]) -> np.ndarray:
    """NaN-aware z-скор: z = (x - mean) / std по ФИНИТНЫМ, NaN сохраняются.

    Если std == 0 (константный вход) — вектор становится полностью NaN
    (сигнала нет, честно).  Детерминированно, без RNG.
    """
    a = np.asarray(v, dtype=np.float64)
    out = np.full_like(a, np.nan)
    m = np.isfinite(a)
    if not m.any():
        return out
    mu = float(np.mean(a[m]))
    sd = float(np.std(a[m]))
    if sd > 0.0:
        out[m] = (a[m] - mu) / sd
    return out


def _pct_rank(v: np.ndarray) -> np.ndarray:
    """Внутри-слотовый ранговый процентиль (ascending, /n), детерминированно."""
    n = len(v)
    r = np.empty(n, dtype=np.float64)
    order = np.argsort(v, kind="stable")
    r[order] = np.arange(1, n + 1, dtype=np.float64)
    return r / float(n)


def slot_rank_ic(score, y_rank, slot_of, *, mask=None,
                 min_names: int = MIN_NAMES) -> float:
    """Перслот-ранговый IC: mean по слотам Pearson(rank_pct_score, rank_pct_y).

    Слоты со строго менее ``min_names`` финитных пар (или с нулевой дисперсией
    ранга) исключаются.  Если ни один слот не достиг порога — ``ValueError``
    (честный fail, а не тихий 0).  Детерминированно, без RNG.
    """
    s = np.asarray(score, dtype=np.float64)
    t = np.asarray(y_rank, dtype=np.float64)
    sl = np.asarray(slot_of, dtype=np.int64)
    if len(s) != len(t) or len(s) != len(sl):
        raise ValueError("slot_rank_ic: длина score/y_rank/slot_of не совпадает")
    m = np.ones(len(s), dtype=bool) if mask is None \
        else np.asarray(mask, dtype=bool)
    if len(m) != len(s):
        raise ValueError("slot_rank_ic: mask length mismatch")
    fin = m & np.isfinite(s) & np.isfinite(t)
    rows = np.flatnonzero(fin)
    if len(rows) < 2:
        raise ValueError("slot_rank_ic: слишком мало финитных пар")
    sls = sl[rows]
    order = np.argsort(sls, kind="stable")
    ss, tt, sls = s[rows][order], t[rows][order], sls[order]
    bounds = np.flatnonzero(np.r_[True, sls[1:] != sls[:-1], True])
    ics: list[float] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if (b - a) < int(min_names):
            continue
        rx = _pct_rank(ss[a:b])
        ry = _pct_rank(tt[a:b])
        if float(np.std(rx)) < 1e-12 or float(np.std(ry)) < 1e-12:
            continue
        ics.append(float(np.corrcoef(rx, ry)[0, 1]))
    if not ics:
        raise ValueError(
            f"slot_rank_ic: ни один слот не достиг min_names={int(min_names)}")
    return float(np.mean(ics))


def _as_mask(sel: Sequence[int] | Sequence[bool], n: int) -> np.ndarray:
    """Нормализация селектора: bool-маска (len==n) или int-индексы -> bool-маска."""
    a = np.asarray(sel)
    if a.dtype.kind == "b":
        if a.shape != (n,):
            raise ValueError(
                f"_as_mask: bool-маска ожидалась длиной {n}, получили {a.shape}")
        return np.asarray(a, dtype=bool).copy()
    idx = np.asarray(a, dtype=np.int64).ravel()
    if len(idx):
        if idx.min() < 0 or idx.max() >= n:
            raise ValueError("_as_mask: индекс выходит за диапазон [0, n)")
    m = np.zeros(n, dtype=bool)
    m[idx] = True
    return m


def inner_purged_split(slot_of, tr, *, train_frac: float = INNER_TRAIN_FRAC,
                       purge: int = INNER_PURGE_SLOTS,
                       embargo: int = INNER_EMBARGO_SLOTS) -> tuple:
    """Внутренний хронологический срез 80/20 на train-строках (мотив cv_folds).

    Слоты считаются хронологически упорядоченными по ``np.unique`` (каноническая
    ``slot_row`` df-c1 / синтетического клона монотонна по (day, hour)).
    Возвращает ``(inner_train_mask, inner_eval_mask)`` — bool-маски по всей
    выборке; eval — самые ПОЗДНИЕ слоты train (20 %), с purge последних
    ``purge`` train-слотов и embargo первых ``embargo`` eval-слотов.
    """
    n = len(slot_of)
    tm = _as_mask(tr, n)
    slots = np.unique(np.asarray(slot_of, dtype=np.int64)[tm])
    ns = len(slots)
    n_tr = int(round(train_frac * ns))
    if n_tr <= 0 or n_tr >= ns:
        raise ValueError(
            f"inner_purged_split: n_train_frac={train_frac} даёт пустой срез "
            f"({n_tr}/{ns} слотов)")
    tr_slots, ev_slots = slots[:n_tr], slots[n_tr:]

    def _mask(slots_in: np.ndarray, exclude: set[int]) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        so = np.asarray(slot_of, dtype=np.int64)
        m = np.zeros(n, dtype=bool)
        m[tm] = np.isin(so[tm], slots_in)
        if exclude:
            m[tm] &= ~np.isin(so[tm], np.fromiter(exclude, dtype=np.int64))
        out = m
        return out

    inner_tr = _mask(tr_slots, set(int(x) for x in tr_slots[-purge:]))
    inner_ev = _mask(ev_slots, set(int(x) for x in ev_slots[:embargo]))
    if not inner_tr.any() or not inner_ev.any():
        raise ValueError(
            "inner_purged_split: срез пуст (слишком маленький train / слишком "
            f"большой embargo={embargo}); уменьшите embargo или увеличьте данные")
    return inner_tr, inner_ev


def _cand_key(c: dict) -> str:
    return "|".join(f"{k}={c[k]}" for k in sorted(c))


# ---------------------------------------------------------------------------
# компонента 1: tuned GBDT rank (XGBoost, GPU fail-fast)
# ---------------------------------------------------------------------------

def select_gbdt_hyperparams(X, y_rank, slot_of, tr, val, *, engine: str = "auto",
                            device: str = "gpu", grid: dict | None = None,
                            seed: int = 20261225) -> tuple:
    """Вложенный выбор hp tuned GBDT на train-части (детерминированный).

    Разбивает ``tr`` по T на единственный внутренний purged-срез 80/20
    (``inner_purged_split``); для каждого кандидата сетки обучает один XGBoost
    ``rank:pairwise`` (движок/устройство как у внешнего прогона) и оценивает
    перслот-ранговый IC на внутреннем eval (``slot_rank_ic``, min_names=20).
    Лучший кандидат по mean-внутреннему IC замораживается на все внешние
    фолды/сиды.  ``val`` НЕ используется (протокол AMEND-4: только внутри train).

    Returns ``(hp, rep)``:
      hp  — {'max_depth': int, 'learning_rate': float, 'min_child_weight': int,
             'n_estimators': int <= 400}; subsample/colsample фикс 0.8 (B1);
      rep — {grid, inner_ic, best_ic, n_folds, n_candidates, split, purge, embargo}.
    """
    grid_ = DEFAULT_GBDT_GRID if grid is None else grid
    for k in ("max_depth", "learning_rate", "min_child_weight", "n_estimators"):
        if k not in grid_:
            raise ValueError(f"select_gbdt_hyperparams: в grid нет ключа {k!r}")
    _as_mask(val, len(X))                      # валидируем, но не используем (протокол)
    itr, iev = inner_purged_split(slot_of, tr)
    Xtr = np.asarray(X, dtype=np.float32)[itr]
    ytr = np.asarray(y_rank, dtype=np.float64)[itr]
    slt = np.asarray(slot_of, dtype=np.int64)[itr]
    Xev = np.asarray(X, dtype=np.float32)[iev]
    yev = np.asarray(y_rank, dtype=np.float64)[iev]
    slev = np.asarray(slot_of, dtype=np.int64)[iev]

    candidates = [dict(zip(grid_.keys(), vals))
                  for vals in itertools.product(*grid_.values())]
    inner_ic: dict[str, float] = {}
    for c in candidates:
        if int(c["n_estimators"]) > 400:
            raise ValueError("select_gbdt_hyperparams: n_estimators > 400")
        pred = fit_lambdarank_xgb(
            Xtr, ytr, slt, Xev,
            n_estimators=int(c["n_estimators"]), seed=int(seed), device=device,
            lr=float(c["learning_rate"]), max_depth=int(c["max_depth"]),
            min_child_weight=float(c["min_child_weight"]),
            subsample=SUBSAMPLE, colsample=COLSAMPLE)[0]
        try:
            inner_ic[_cand_key(c)] = round(
                slot_rank_ic(pred, yev, slev, min_names=MIN_NAMES), 4)
        except ValueError:
            inner_ic[_cand_key(c)] = -float("inf")
    best = max(candidates, key=lambda c: inner_ic[_cand_key(c)])
    best_ic = inner_ic[_cand_key(best)]
    if not np.isfinite(best_ic):
        raise ValueError(
            "select_gbdt_hyperparams: ни один кандидат не дал финитного IC "
            "(слишком мало данных / embargo выхолостил eval)")
    hp = {
        "max_depth": int(best["max_depth"]),
        "learning_rate": float(best["learning_rate"]),
        "min_child_weight": int(best["min_child_weight"]),
        "n_estimators": int(best["n_estimators"]),
    }
    rep = {
        "grid": {k: list(v) for k, v in grid_.items()},
        "inner_ic": inner_ic,
        "best_ic": float(best_ic),
        "n_folds": 1,
        "n_candidates": int(len(candidates)),
        "split": "80/20 chrono slots + purge/embargo",
        "purge_slots": int(INNER_PURGE_SLOTS),
        "embargo_slots": int(INNER_EMBARGO_SLOTS),
        "device": str(device),
    }
    return hp, rep


def fit_predict_gbdt_rank_v3(X_tr, y_rank, slot_of_tr, X_pr, hp, *,
                             seeds: Sequence[int] = SEEDS_GBDT,
                             engine: str = "auto", device: str = "gpu") -> tuple:
    """XGB ``rank:pairwise`` GPU fail-fast, ровно ``hp['n_estimators']`` деревьев.

    БЕЗ раннего стопа по внешнему eval (OOF честный); ``pred`` = mean по 5 сидам.
    Входные матрицы уже извлечены харнессом (X_tr — train, X_pr — predict);
    impute/standardize — сделал харнесс (GBDT-путь standardize=False).

    Returns ``(pred, meta)``; meta — {hp, engine, device, seeds, groups, n_fit}.
    """
    if engine not in ("auto", "xgboost"):
        raise ValueError(
            f"surge_model: только XGBoost-движок (AMEND-4); engine={engine!r} "
            "не поддерживается (используйте 'auto' или 'xgboost')")
    if device not in ("gpu", "cpu"):
        raise ValueError(f"unknown GBDT device {device!r} (use 'gpu' or 'cpu')")
    if device == "gpu" and not cuda_available_torch():
        raise RuntimeError(
            "surge_model GBDT: device='gpu' запрошен, но CUDA недоступна "
            "(RULES 6); тихий переход на CPU запрещён")
    need = ("max_depth", "learning_rate", "min_child_weight", "n_estimators")
    miss = [k for k in need if k not in hp]
    if miss:
        raise ValueError(f"fit_predict_gbdt_rank_v3: hp не содержит {miss}")
    if int(hp["n_estimators"]) > 400:
        raise ValueError("fit_predict_gbdt_rank_v3: n_estimators <= 400")
    X_tr = np.asarray(X_tr, dtype=np.float32)
    X_pr = np.asarray(X_pr, dtype=np.float32)
    y_rank = np.asarray(y_rank, dtype=np.float64)
    slot_of_tr = np.asarray(slot_of_tr, dtype=np.int64)
    if len(X_tr) != len(y_rank) or len(X_tr) != len(slot_of_tr):
        raise ValueError("fit_predict_gbdt_rank_v3: dim mismatch X_tr/y_rank/slot")

    acc = np.zeros(len(X_pr), dtype=np.float64)
    for sd in seeds:
        p = fit_lambdarank_xgb(
            X_tr, y_rank, slot_of_tr, X_pr,
            n_estimators=int(hp["n_estimators"]), seed=int(sd), device=device,
            lr=float(hp["learning_rate"]), max_depth=int(hp["max_depth"]),
            min_child_weight=float(hp["min_child_weight"]),
            subsample=SUBSAMPLE, colsample=COLSAMPLE)[0]
        acc += p
    pred = acc / len(seeds)
    ids, gs = build_rank_groups(slot_of_tr, np.isfinite(y_rank))
    meta = {
        "hp": dict(hp),
        "engine": "xgboost",
        "device": str(device),
        "seeds": tuple(int(s) for s in seeds),
        "groups": int(len(gs)),
        "n_fit": int(len(ids)),
    }
    return pred, meta


# ---------------------------------------------------------------------------
# компонента 2: rank-MLP (детерминированный torch, pairwise-CE по слоту)
# ---------------------------------------------------------------------------

class RankMLP(nn.Module):
    """Однослойный rank-MLP: Linear(input)->ReLU->Dropout?->Linear(hidden->1).

    Прямой pairwise-CE-ранкер (rank_head='pairwise' мотив hh_n1_multitask);
    ширина скрытого слоя ``n_hidden=128``.  ``dropout`` — только в обучении
    (в eval Dropout = Identity).  fp32, без AMP.
    """

    def __init__(self, n_feat: int, n_hidden: int = MLP_HIDDEN,
                 dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, int(n_hidden)),
            nn.ReLU(),
            nn.Dropout(p=float(dropout)) if float(dropout) > 0.0
            else nn.Identity(),
            nn.Linear(int(n_hidden), 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _rank_pairwise_loss(r, pairs, rows, t_rank) -> torch.Tensor:
    """Pairwise-CE по слоту (адаптация pairwise-ветки ``_compute_loss`` N1)."""
    if pairs is None or len(pairs) == 0:
        return torch.zeros((), dtype=torch.float32, device=r.device)
    i = pairs[:, 0]
    j = pairs[:, 1]
    li = r.float()[i]
    lj = r.float()[j]
    swap = t_rank[rows[i]] < t_rank[rows[j]]
    hi = torch.where(swap, lj, li)
    lo = torch.where(swap, li, lj)
    return F.softplus(-(hi - lo)).mean()


def _fit_rank_mlp_seed(Xa, tr_fr, pr_mat, y_rank, slot_of, seed, dev, n_epochs,
                       lr, dropout) -> np.ndarray:
    """Один сид: фикс. эпоф, seeded-перетасовка (numpy rng seed*100_003+ep),
    deterministic_torch + fp32, pairwise-CE.  Возвращает предсказание на pr_mat."""
    t_rank = torch.from_numpy(y_rank).to(dev)
    n_feat = Xa.shape[1]
    with deterministic_torch(int(seed)):
        net = RankMLP(n_feat, n_hidden=MLP_HIDDEN, dropout=float(dropout)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=float(lr),
                                weight_decay=MLP_WD)
        for ep in range(int(n_epochs)):
            rng = np.random.default_rng(int(seed) * 100_003 + int(ep))
            blocks = _epoch_blocks(tr_fr, slot_of, rng)
            net.train()
            for rows, pairs in _slot_batches(blocks, MLP_BATCH):
                xb = torch.from_numpy(np.ascontiguousarray(Xa[rows])).to(dev)
                opt.zero_grad()
                loss = _rank_pairwise_loss(net(xb), pairs, rows, t_rank)
                loss.backward()
                opt.step()
    net.eval()
    pr = np.full(len(pr_mat), np.nan, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(pr_mat), MLP_BATCH):
            xb = torch.from_numpy(np.ascontiguousarray(
                pr_mat[s:s + MLP_BATCH])).to(dev)
            pr[s:s + MLP_BATCH] = net(xb).float().cpu().numpy()
    return pr


def fit_predict_mlp_rank(X_tr, y_rank, slot_of_tr, X_pr, hp, *,
                         seeds: Sequence[int] = SEEDS_MLP,
                         device: str = "gpu") -> tuple:
    """Детерминированный 5-сидовый rank-MLP (OOF честный: фикс. эпохи).

    Вход X уже imputed+z (standardize=True) — путь NN; модели не impute'ят.
    CUDA fail-fast (device='gpu' без CUDA -> RuntimeError, без тихого CPU);
    device='cpu' — явно (тесты/smoke).

    Returns ``(pred, meta)``; meta — {hp, device, seeds, n_hidden, n_train,
    per_seed}.
    """
    dev = torch_device(device)                    # fail-fast ('gpu'->'cuda')
    Xa = np.asarray(X_tr, dtype=np.float32)
    if Xa.ndim != 2:
        raise ValueError(f"fit_predict_mlp_rank: X_tr должен быть 2-D, got {Xa.ndim}")
    y_rank = np.asarray(y_rank, dtype=np.float64)
    slot_of_tr = np.asarray(slot_of_tr, dtype=np.int64)
    if len(Xa) != len(y_rank) or len(Xa) != len(slot_of_tr):
        raise ValueError("fit_predict_mlp_rank: dim mismatch X_tr/y_rank/slot")
    tr_fr = np.flatnonzero(np.isfinite(y_rank))
    if len(tr_fr) < MIN_TRAIN_MLP:
        raise ValueError(
            f"fit_predict_mlp_rank: слишком мало финитных train-строк "
            f"({len(tr_fr)} < {MIN_TRAIN_MLP})")
    n_epochs = int(hp["n_epochs"])
    lr = float(hp["lr"])
    dropout = float(hp["dropout"])
    pr_mat = np.asarray(X_pr, dtype=np.float32)
    acc = np.zeros(len(pr_mat), dtype=np.float64)
    metas = []
    for sd in seeds:
        p = _fit_rank_mlp_seed(Xa, tr_fr, pr_mat, y_rank, slot_of_tr, int(sd),
                               dev, n_epochs, lr, dropout)
        metas.append({"seed": int(sd), "n_epochs": n_epochs, "lr": lr,
                      "dropout": dropout, "n_train": int(len(tr_fr))})
        acc += p
    pred = acc / len(seeds)
    meta = {
        "hp": dict(hp),
        "device": str(dev),
        "seeds": tuple(int(s) for s in seeds),
        "n_hidden": int(MLP_HIDDEN),
        "n_train": int(len(tr_fr)),
        "per_seed": metas,
    }
    return pred, meta


def select_mlp_hyperparams(X, y_rank, slot_of, tr, val, *, device: str = "gpu",
                           grid: dict | None = None,
                           seed: int = 20261225) -> tuple:
    """Вложенный выбор hp rank-MLP (аналог select_gbdt_hyperparams).

    Тот же внутренний purged-срез 80/20 по T; для каждого кандидата
    {n_epochs, lr, dropout} — один seed (``seed``) для скорости (финальный
    fit — 5 сидов SEEDS_MLP); критерий — перслот-ранговый IC на внутреннем
    eval.  ``val`` НЕ используется (протокол).  X уже imputed+z на входе.

    Returns ``(hp, rep)``: hp — {n_epochs, lr, dropout};
    rep — {grid, inner_ic, best_ic, n_folds, n_candidates, split}.
    """
    grid_ = DEFAULT_MLP_GRID if grid is None else grid
    for k in ("n_epochs", "lr", "dropout"):
        if k not in grid_:
            raise ValueError(f"select_mlp_hyperparams: в grid нет ключа {k!r}")
    _as_mask(val, len(X))
    itr, iev = inner_purged_split(slot_of, tr)
    Xtr = np.asarray(X, dtype=np.float32)[itr]
    ytr = np.asarray(y_rank, dtype=np.float64)[itr]
    slt = np.asarray(slot_of, dtype=np.int64)[itr]
    Xev = np.asarray(X, dtype=np.float32)[iev]
    yev = np.asarray(y_rank, dtype=np.float64)[iev]
    slev = np.asarray(slot_of, dtype=np.int64)[iev]

    candidates = [dict(zip(grid_.keys(), vals))
                  for vals in itertools.product(*grid_.values())]
    inner_ic: dict[str, float] = {}
    for c in candidates:
        pred, _ = fit_predict_mlp_rank(
            Xtr, ytr, slt, Xev, dict(c), seeds=(int(seed),), device=device)
        try:
            inner_ic[_cand_key(c)] = round(
                slot_rank_ic(pred, yev, slev, min_names=MIN_NAMES), 4)
        except ValueError:
            inner_ic[_cand_key(c)] = -float("inf")
    best = max(candidates, key=lambda c: inner_ic[_cand_key(c)])
    best_ic = inner_ic[_cand_key(best)]
    if not np.isfinite(best_ic):
        raise ValueError(
            "select_mlp_hyperparams: ни один кандидат не дал финитного IC")
    hp = {
        "n_epochs": int(best["n_epochs"]),
        "lr": float(best["lr"]),
        "dropout": float(best["dropout"]),
    }
    rep = {
        "grid": {k: list(v) for k, v in grid_.items()},
        "inner_ic": inner_ic,
        "best_ic": float(best_ic),
        "n_folds": 1,
        "n_candidates": int(len(candidates)),
        "split": "80/20 chrono slots + purge/embargo",
        "device": str(device),
    }
    return hp, rep


# ---------------------------------------------------------------------------
# компонента 3: constrained-стек (симплекс w, проективный градиент)
# ---------------------------------------------------------------------------

def _project_simplex(w: np.ndarray) -> np.ndarray:
    """Евклидова проекция на {w >= 0, sum(w) = 1} (water-filling, детерминизм).

    Локальная копия мотива ``ensemble_v4._project_simplex``.
    """
    u = np.sort(np.asarray(w, dtype=np.float64))[::-1]
    cssv = np.cumsum(u)
    k = np.nonzero(u * np.arange(1, len(u) + 1) > cssv - 1.0)[0]
    rho = int(k[-1])
    theta = (cssv[rho] - 1.0) / float(rho + 1)
    return np.maximum(np.asarray(w, dtype=np.float64) - theta, 0.0)


def _projected_gradient_simplex(X: np.ndarray, y: np.ndarray, *, w0: np.ndarray,
                                max_iter: int = 3000, tol: float = 1e-12) -> tuple:
    """Детерминированный проективный градиент MSE ``|Xw - y|^2`` под симплексом.

    Шаг по Липшиц-константе ``2/n * ||X||_2^2`` (MSE = среднеквадратичное),
    iterate ``w = proj_simplex(w - lr*grad)`` до сходимости / max_iter.
    Без RNG, без доступа к данным кроме X/y.  Возвращает ``(w, info)``.
    """
    n = len(X)
    lip = (2.0 / n) * float(np.linalg.norm(X, ord=2) ** 2) + 1e-12
    lr = min(1.0, 1.0 / lip)
    w = np.asarray(w0, dtype=np.float64).astype(np.float64).copy()
    w = np.maximum(w, 0.0)
    w = w / (w.sum() + 1e-12)
    f_prev = float("inf")
    n_iter = 0
    for it in range(int(max_iter)):
        r = X @ w - y
        f = float(np.dot(r, r)) / n
        if abs(f_prev - f) < tol:
            break
        f_prev = f
        g = (2.0 / n) * (X.T @ r)
        w = _project_simplex(w - lr * g)
        n_iter += 1
    w = np.maximum(w, 0.0)
    w = w / (w.sum() + 1e-12)
    r = X @ w - y
    f_final = float(np.dot(r, r)) / n
    return w, {"n_iter": int(n_iter), "objective": float(f_final)}


def stack_simplex_weights(oof_gbdt, oof_mlp, y_rank, *, w0: np.ndarray | None = None,
                          max_iter: int = 3000) -> tuple:
    """Веса симплекса ``w>=0, sum=1``: min MSE ``||z(vstack)-z(y_rank)||^2``.

    Минимизация по ОБЩИМ финитным ячейкам двух OOF (и финитному y_rank);
    z — ``zscore_finite`` (NaN-keep).  Детерминированный проективный градиент
    (мотив ``ensemble_v4``).  Возвращает ``(w, info)`` — info {loss, solver,
    n_iter, w, best_loss, n_common, n_eval}.
    """
    zg = zscore_finite(oof_gbdt)
    zm = zscore_finite(oof_mlp)
    zy = zscore_finite(y_rank)
    common = np.isfinite(zg) & np.isfinite(zm) & np.isfinite(zy)
    n_common = int(common.sum())
    if n_common < 2:
        raise ValueError(
            f"stack_simplex_weights: только {n_common} общих финитных ячеек "
            "(нужно >= 2); проверьте OOF-матрицы/NaN-паттерн")
    Xd = np.column_stack([zg[common], zm[common]])
    yd = zy[common]
    w_init = (np.asarray(w0, dtype=np.float64) if w0 is not None
              else np.full(2, 0.5))
    if w_init.shape != (2,):
        raise ValueError("stack_simplex_weights: w0 должен быть длины 2")
    w, pg_info = _projected_gradient_simplex(
        Xd, yd, w0=w_init, max_iter=int(max_iter))
    f_final = pg_info["objective"]
    info = {
        "loss": "mse",
        "solver": "projected_gradient",
        "n_iter": int(pg_info["n_iter"]),
        "w": [float(w[0]), float(w[1])],
        "best_loss": float(f_final),
        "n_common": int(n_common),
        "n_eval": int(n_common),
    }
    return w, info


def apply_stack_score(S_gbdt, S_mlp, w) -> np.ndarray:
    """Стек-скор: ``S = w[0]*z(S_gbdt) + w[1]*z(S_mlp)`` (NaN-aware, по матрице).

    NaN-aware z по матрице (мотив ``blend_score`` канона P0); результат NaN там,
    где хотя бы одна компонента не финитна.  Возвращает ``(n_slots, m_names)``.
    """
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (2,):
        raise ValueError(f"apply_stack_score: w должен быть длины 2, got {w.shape}")
    if float(w.min()) < 0.0 or abs(float(w.sum()) - 1.0) > 1e-9:
        raise ValueError(
            "apply_stack_score: w должен лежать на симплексе (w>=0, sum=1)")
    z1 = zscore_finite(S_gbdt)
    z2 = zscore_finite(S_mlp)
    both = np.isfinite(z1) & np.isfinite(z2)
    out = np.full_like(z1, np.nan)
    out[both] = float(w[0]) * z1[both] + float(w[1]) * z2[both]
    return out


__all__ = [
    "SEEDS_GBDT", "SEEDS_MLP", "MIN_NAMES", "MLP_HIDDEN", "MLP_BATCH", "MLP_WD",
    "DEFAULT_GBDT_GRID", "DEFAULT_MLP_GRID",
    "INNER_TRAIN_FRAC", "INNER_PURGE_SLOTS", "INNER_EMBARGO_SLOTS",
    "zscore_finite", "slot_rank_ic", "inner_purged_split",
    "select_gbdt_hyperparams", "fit_predict_gbdt_rank_v3",
    "RankMLP", "fit_predict_mlp_rank", "select_mlp_hyperparams",
    "stack_simplex_weights", "apply_stack_score",
]
