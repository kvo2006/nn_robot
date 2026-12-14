r"""S4 SF-Net (PLAN-20261213j SIGNAL-FORGE; pre-reg T-20261214-40).

Primary artifact-producing wave: a small non-linear ranker of the residual
``net_R`` above the blind ``dyield`` rule, on the frozen SF-DS1 event dataset.
Gate (verbatim S1 protocol): book-delta vs blind(dyield) on ``event_cost``
>= +0.15 %/month with month-block bootstrap B=2000 (seed 20261214) CI LB > 0;
placebo (within-month permutation of ``pred_resid``, seed 20261213, B=200)
real delta >= q99.  This module is PURE (no I/O, no network, no 1m lake):
all I/O lives in ``scripts/diag/sf_s4_20261214.py``.

Contract (mirrors the pre-reg block in ``docs/experiments/TRIALS.md``):

* Features: 15 PIT numeric columns (already frozen in sf_ds1) month-z-scored
  with the verbatim ``z_by_month`` from ``scripts/diag/sf_s1_20261214.py``,
  NaN->0, plus ``family`` one-hot (M1a/M1b) -> d_in=17, fixed column order.
  ``ret_d`` is EXCLUDED (AMEND A2, red-team SA-2): for M1a ``R == -ret_d/sigma``
  exactly (784/784, corr=1.0) -> mechanical target leak; for M1b it is the
  day-0 leg of the 6-day window.
* Two architectures: A="mlp" (d->64->32->1, ReLU, Dropout .2/.1) and
  B="attn" (self-attention over samples, Q/K/V Linear(d,d),
  attn = softmax(Q@K.T/sqrt(d))@V, concat [x, ctx] ->64->1).  Both ~<=5k params.
* Training: full-batch Adam (no shuffle, no mini-batching), fixed
  ``epochs=400``, lr=1e-3, wd=1e-4, loss = ``MSE(res) + hinge_lambda *
  mean(pairwise_hinge)`` over ``n_pairs`` FIXED index pairs drawn from
  ``np.random.RandomState(cfg.seed)`` (data-independent positions -> bit-stable).
* Determinism: ``torch.use_deterministic_algorithms(True)``, cudnn.benchmark
  off, per-call ``torch.manual_seed(cfg.seed)`` (+cuda manual_seed_all), fixed
  seed per (arch, seed) run, bf16 AMP on the linear/attention part (fp32 loss
  outside autocast, mirroring ``models/event_ev.py``).  ``amp=False`` -> pure
  fp32 everywhere.  Prior torch determinism flags are restored on exit.
* CUDA: default device is cuda when available, else cpu; requesting a cuda
  device with CUDA unavailable is a hard RuntimeError (RULES 6, no silent
  CPU fallback).  The harness additionally fail-fasts on missing CUDA for
  non-smoke runs.

Pure module: deterministic on CPU and CUDA; usable by unit tests in-memory.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]

#: The 15 frozen PIT numeric features (sf_ds1 schema, 0 NaN by manifest).
#: ``ret_d`` is EXCLUDED (AMEND A2, red-team SA-2): for M1a ``R == -ret_d/sigma``
#: exactly (784/784, corr(ret_d/sigma, R)=1.0) -> mechanical target leak; for
#: M1b ``ret_d`` is the day-0 leg of the 6-day window.
FEATURES: tuple[str, ...] = (
    "sigma", "sigma_rc", "dyield", "dividend_net", "gap",
    "ret_1", "ret_5", "ret_21", "dist_high",
    "liq_log", "vol_z", "age_days", "pv_intra", "pv_range",
    "value_20",
)
#: Family one-hot order (fixed; unknown families map to zeros).
FAMILIES: tuple[str, ...] = ("M1a", "M1b")
#: Total input width (15 numeric + 2 one-hot).
D_IN: int = len(FEATURES) + len(FAMILIES)
#: Label columns that must NEVER be part of the features (PIT audit).
LABEL_COLS: tuple[str, ...] = ("R", "R_d1", "R_d5", "net_R", "cost_R")

DEFAULT_EPOCHS = 400
DEFAULT_LR = 1e-3
DEFAULT_WD = 1e-4
DEFAULT_N_PAIRS = 1024
DEFAULT_HINGE_LAMBDA = 0.5
HIDDEN_A = (64, 32)          # MLP hidden sizes
HIDDEN_B = 64                # attention head hidden size


def z_by_month(s: pd.Series, month: pd.Series) -> pd.Series:
    """Verbatim from scripts/diag/sf_s1_20261214.py (do NOT change)."""
    g = month.copy()
    m = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std") + 1e-9
    return (s - m) / sd


@dataclass
class SFNetConfig:
    """Training/architecture config for one SF-Net run.

    ``device`` is an extension (empty -> auto: cuda if available else cpu);
    it is required so unit tests can force CPU determinism.
    """
    d_in: int = D_IN
    arch: str = "A"               # "A" = mlp, "B" = feature/sample attention
    seed: int = 7
    epochs: int = DEFAULT_EPOCHS
    lr: float = DEFAULT_LR
    wd: float = DEFAULT_WD
    dropout: tuple[float, float] = (0.2, 0.1)
    amp: bool = True
    n_pairs: int = DEFAULT_N_PAIRS
    hinge_lambda: float = DEFAULT_HINGE_LAMBDA
    device: str = ""              # "" -> auto (cuda|cpu); "cpu"/"cuda" override


def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def resolve_device(requested: str = "") -> str:
    d = str(requested).strip().lower()
    if not d:
        return "cuda" if cuda_available() else "cpu"
    if d.startswith("cuda") and not cuda_available():
        raise RuntimeError(
            "sf_net: device 'cuda' requested but CUDA unavailable "
            "(RULES 6 -- no silent CPU fallback)")
    return d


# ---------------------------------------------------------------------------
# Determinism helpers (mirror models/event_ev.py, with restore-on-exit)
# ---------------------------------------------------------------------------
def _deterministic_enabled() -> bool:
    """Getter with version fallback (torch renamed the API over releases)."""
    for name in ("are_deterministic_algorithms_enabled",
                 "is_deterministic_algorithms_enabled"):
        fn = getattr(torch, name, None)
        if fn is not None:
            try:
                return bool(fn())
            except Exception:
                return False
    return False


def enable_determinism() -> tuple[bool, bool, bool]:
    """Turn ON torch determinism, returning prior state for a symmetric restore."""
    prev_det = _deterministic_enabled()
    prev_cudnn = bool(torch.backends.cudnn.deterministic)
    prev_bench = bool(torch.backends.cudnn.benchmark)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return prev_det, prev_cudnn, prev_bench


def restore_determinism(prev: tuple[bool, bool, bool]) -> None:
    torch.use_deterministic_algorithms(prev[0], warn_only=False)
    torch.backends.cudnn.deterministic = prev[1]
    torch.backends.cudnn.benchmark = prev[2]


@contextmanager
def autocast_ctx(cfg: SFNetConfig, device: str) -> Iterator[None]:
    """bf16 autocast on CUDA/amp; identity otherwise (mirrors event_ev).

    ``loss is computed in fp32 outside this context`` (caller's contract).
    """
    if cfg.amp and device.startswith("cuda"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------
class SFMlp(nn.Module):
    """Arch A: plain MLP d -> 64 -> 32 -> 1 (ReLU, Dropout .2/.1)."""

    def __init__(self, d_in: int, dropout: tuple[float, float] = (0.2, 0.1)):
        super().__init__()
        h1, h2 = HIDDEN_A
        self.net = nn.Sequential(
            nn.Linear(d_in, h1), nn.ReLU(inplace=True), nn.Dropout(dropout[0]),
            nn.Linear(h1, h2), nn.ReLU(inplace=True), nn.Dropout(dropout[1]),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SFAttn(nn.Module):
    """Arch B: self-attention across samples, Q/K/V = Linear(d,d).

    ``attn = softmax(Q @ K^T / sqrt(d)) @ V`` then concat original features,
    head ``2d -> 64 -> 1``.  Deterministic (matmul + softmax only).
    """

    def __init__(self, d_in: int, dropout: tuple[float, float] = (0.2, 0.1)):
        super().__init__()
        self.q = nn.Linear(d_in, d_in)
        self.k = nn.Linear(d_in, d_in)
        self.v = nn.Linear(d_in, d_in)
        self.scale = d_in ** -0.5
        self.head = nn.Sequential(
            nn.Linear(2 * d_in, HIDDEN_B),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout[1]),
            nn.Linear(HIDDEN_B, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q(x), self.k(x), self.v(x)
        a = F.softmax((q @ k.t()) * self.scale, dim=-1)
        ctx = a @ v
        h = torch.cat([x, ctx], dim=-1)
        return self.head(h).squeeze(-1)


def build_net(cfg: SFNetConfig) -> nn.Module:
    arch = str(cfg.arch).strip().lower()
    if arch in ("a", "mlp"):
        return SFMlp(cfg.d_in, cfg.dropout)
    if arch in ("b", "attn"):
        return SFAttn(cfg.d_in, cfg.dropout)
    raise ValueError(f"sf_net: unknown arch {cfg.arch!r}")


# ---------------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> np.ndarray:
    """Month-z-scored numeric features (verbatim S1) + family one-hot, NaN->0.

    Fixed column order: the 15 ``FEATURES`` in order, then ``FAMILIES`` one-hot
    in order (M1a, M1b).  Returns ``float64 (n, 17)``.
    """
    for c in FEATURES:
        if c not in df.columns:
            raise KeyError(f"sf_net: missing feature column {c!r}")
    for c in ("month", "family"):
        if c not in df.columns:
            raise KeyError(f"sf_net: missing column {c!r}")

    parts: list[np.ndarray] = []
    for c in FEATURES:
        z = z_by_month(df[c].astype(float), df["month"])
        parts.append(np.nan_to_num(z.to_numpy(dtype=np.float64), nan=0.0,
                                   posinf=0.0, neginf=0.0))
    fam = df["family"].astype(str).to_numpy()
    one = np.zeros((len(df), len(FAMILIES)), dtype=np.float64)
    for i, f in enumerate(FAMILIES):
        one[fam == f, i] = 1.0
    parts.extend(one[:, i] for i in range(len(FAMILIES)))
    return np.column_stack(parts)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def _fixed_pairs(n: int, n_pairs: int, seed: int) -> np.ndarray:
    """Fixed (seed, n)-dependent index pairs; i != j guaranteed.

    Data-independent positions given (seed, n) -> bit-stable across runs.
    ``n < 2`` or ``n_pairs <= 0`` -> empty (hinge disabled).
    """
    if n < 2 or n_pairs <= 0:
        return np.zeros((0, 2), dtype=np.int64)
    rs = np.random.RandomState(seed)
    pairs = rs.randint(0, n, size=(n_pairs, 2)).astype(np.int64)
    same = pairs[:, 0] == pairs[:, 1]
    pairs[same, 1] = (pairs[same, 1] + 1) % n
    return pairs


def sfnet_loss(pred: torch.Tensor, res: torch.Tensor,
               pairs: np.ndarray, cfg: SFNetConfig) -> torch.Tensor:
    """fp32 loss: MSE(res) + hinge_lambda * mean pairwise hinge.

    Hinge encourages ``pred_i > pred_j`` when ``res_i > res_j``:
    ``clamp(1 - sign(res_i - res_j) * (pred_i - pred_j), min=0)``; pairs with
    equal residual contribute 0.
    """
    mse = F.mse_loss(pred, res)
    if pairs.shape[0] == 0:
        hinge = torch.zeros((), device=pred.device)
    else:
        i = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=pred.device)
        j = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=pred.device)
        yd = res[i] - res[j]
        pd_ = pred[i] - pred[j]
        h = torch.clamp(1.0 - torch.sign(yd) * pd_, min=0.0)
        mk = yd != 0
        hinge = (h[mk].mean() if bool(mk.any())
                 else torch.zeros((), device=pred.device))
    return mse + cfg.hinge_lambda * hinge


# ---------------------------------------------------------------------------
# Training / inference
# ---------------------------------------------------------------------------
def train_sfnet(X: np.ndarray, res: np.ndarray, cfg: SFNetConfig) -> nn.Module:
    """Train one SF-Net (full-batch Adam, deterministic) and return it (eval).

    ``X`` is ``(n, cfg.d_in)`` pre-built (build_features output); ``res`` is the
    target residual ``y - b1*dy`` on the fit rows.
    """
    X = np.array(X, dtype=np.float64, copy=True)
    res = np.array(res, dtype=np.float64, copy=True)
    if X.ndim != 2 or X.shape[1] != cfg.d_in:
        raise ValueError(
            f"sf_net: X shape {X.shape} != (n, {cfg.d_in})")
    if X.shape[0] != res.shape[0]:
        raise ValueError(
            f"sf_net: X {X.shape[0]} vs res {res.shape[0]} row mismatch")

    device = resolve_device(cfg.device)
    prev = enable_determinism()
    try:
        torch.manual_seed(cfg.seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(cfg.seed)
        model = build_net(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                               weight_decay=cfg.wd)

        xt = torch.as_tensor(X, dtype=torch.float32, device=device)
        yt = torch.as_tensor(res, dtype=torch.float32, device=device)
        mask = torch.isfinite(yt)
        if int(mask.sum()) == 0:
            raise ValueError("sf_net: no finite residuals in fit rows")
        xf, yf = xt[mask], yt[mask]
        pairs = _fixed_pairs(len(yf), cfg.n_pairs, cfg.seed)

        for _ in range(cfg.epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(cfg, device):
                pred = model(xf)
            # Loss OUTSIDE autocast -> fp32 math (torch policy: mse safe fp32).
            loss = sfnet_loss(pred.float(), yf, pairs, cfg)
            loss.backward()
            opt.step()
        model.eval()
        return model
    finally:
        restore_determinism(prev)


def predict_sfnet(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Eval-mode fp32 predictions ``(n,)`` (no gradients, no dropout)."""
    device = next(model.parameters()).device
    xt = torch.as_tensor(np.asarray(X, dtype=np.float64),
                         dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        if device.type.startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xt)
        else:
            out = model(xt)
    return out.float().detach().cpu().numpy()
