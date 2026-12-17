r"""E3 FoundryNet Stage B/C — per-event tabular models (PLAN-20261215k §2.3/§2.6/§5, T-20261215-46).

Adapted to the E1/E2 kills (STATE §3): **no** panel encoder (E2 kill), **no**
channels/path (E1 fed: —), **no** M2.  Pure per-event tabular models on the
frozen sf_ds2 PIT store (`sha 606d00c4…`, train-only).  Features are intrinsic
to the store (PIT = bars up to the day before the event), so there is no
cross-source matching — the E2 MEDIUM-tracker «match ≤ day of entry − 1» is
satisfied by construction.

Models:
  * :class:`TabMMini` — TabM-mini: K virtual MLPs (column-interleaved shared
    weights) + gating (attention) pooling over the K experts + optional family
    FiLM adapters (PLAN «адаптеры»).  Objectives (ablations §2.6): MSE
    (без listwise/SPO+), :func:`listwise_loss` (Stage B ListNet) and
    :func:`spop_loss` (Stage C — reward-weighted soft selection, the
    differentiable surrogate of the caps book, a documented relaxation of the
    hard top-cap with log-τ annealing 1 → 0.1 over epochs).
  * GBDT (LightGBM regression / lambdarank) lives in the canon script
    ``scripts/diag/ef_e3_20261217.py`` (torch-free module keeps tests CPU-only).

Ablations mapping (§2.6, what remains applicable after the kills):
  * GBDT-only      = ``gbdt_mse`` (+ ``gbdt_listwise`` for «GBDT без listwise»)
  * TabM-only      = ``tabm_mse``
  * без listwise   = MSE objective (no ListNet)
  * без SPO+       = ListNet objective, no decision term
  * без адаптеров  = ``tabm_mse_no_adapt`` (family as plain numeric, no FiLM)
  * N/A (kill/нет входа, документировано в TRIALS): Stage A, M2, path, twin,
    SSM↔TCN.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ----------------------------------------------------------------------------
# frozen feature schema (sf_ds2, PIT; shared by all models)
# ----------------------------------------------------------------------------
# 11 numeric PIT features stored in sf_ds2.  The BLIND anchor is the dividend
# yield: ``dyield`` is deliberately EXCLUDED from X, and so is its numerator
# ``dividend_net`` (a direct dyield-proxy — keeping it would let the model
# re-fit the blind edge nonlinearly, which the partial-IC gate distinguishes
# from genuine orthogonal skill only linearly in rank space).  The model's
# target is the dyield-*residual* (E1/S1 two-stage: res = z(net_R) − b1·z(dyield)),
# and the judged product score = z(dyield) + W·z(res_pred) (E1-verbatim).
PIT_FEATURES: tuple[str, ...] = (
    "dividend_net", "ret_1", "ret_5", "ret_21", "dist_high", "liq_log",
    "vol_z", "age_days", "pv_intra", "pv_range", "value_20",
)
# dyield numerator — excluded (blind-rule proxy, see module docstring).
DYIELD_PROXY: tuple[str, ...] = ("dividend_net",)
# actual model features: PIT store minus the blind anchor proxies.
MODEL_FEATURES: tuple[str, ...] = tuple(c for c in PIT_FEATURES
                                        if c not in DYIELD_PROXY)
X_COLS: tuple[str, ...] = MODEL_FEATURES + ("family",)

# Excluded from X (verified by tests/test_ef_e3.py — forward/диагностика/blind):
FORWARD_OR_DIAG = ("R", "R_d1", "R_d5", "sigma", "sigma_rc", "gap", "ret_d")
BLIND_OR_COST = ("dyield", "cost_frac", "cost_R", "cost_R_stock")

FAMILY_ORDER: tuple[str, ...] = ("M1a", "M1b")
FAM2I: dict[str, int] = {f: i for i, f in enumerate(FAMILY_ORDER)}

MIN_CELL_N_LIST = 2          # listwise/SPO+ need a real list


# ----------------------------------------------------------------------------
# targets / cells / weights (§2.6 month-balance)
# ----------------------------------------------------------------------------
def z_group(s, family, month) -> pd.Series:
    """Within (family, month) z-score (E1 canon y)."""
    s = pd.Series(np.asarray(s, dtype=float), index=np.arange(len(s)))
    family = pd.Series(np.asarray(family), index=np.arange(len(s)))
    month = pd.Series(np.asarray(month), index=np.arange(len(s)))
    g = pd.DataFrame({"s": s, "f": family, "m": month})
    m = g.groupby(["f", "m"])["s"].transform("mean")
    sd = g.groupby(["f", "m"])["s"].transform("std") + 1e-9
    return (g["s"] - m) / sd


def build_cells(df: pd.DataFrame) -> tuple[list[np.ndarray], list[tuple[str, str]]]:
    """``(list of row-index arrays, list of (family, month))`` per cell (n≥2)."""
    idxs: list[np.ndarray] = []
    keys: list[tuple[str, str]] = []
    for (fam, month), idx in df.groupby(["family", "month"]).groups.items():
        i = np.asarray(idx, dtype=np.int64)
        if len(i) >= MIN_CELL_N_LIST:
            idxs.append(i)
            keys.append((str(fam), str(month)))
    return idxs, keys


def cell_month_count(keys: list[tuple[str, str]]) -> np.ndarray:
    """Per-cell weight = 1/(# cells in the same month) — month-balance (§2.6)."""
    cnt = Counter(m for _, m in keys)
    return np.array([1.0 / max(cnt[m], 1) for _, m in keys], dtype=np.float64)


def month_sample_weight(months: np.ndarray) -> np.ndarray:
    """Per-row weight = 1/(# train rows in the same month) — month-balance."""
    uniq, inv = np.unique(months, return_inverse=True)
    n = np.bincount(inv)
    return (1.0 / np.maximum(n[inv], 1)).astype(np.float64)


# ----------------------------------------------------------------------------
@dataclass
class TabMConfig:
    d: int = 64
    k: int = 16
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-2
    epochs: int = 300
    grad_clip: float = 1.0
    purpose_loss: int = 0     # 0 MSE / 1 ListNet / 2 ListNet+SPO+
    use_film: bool = True
    tau: float = 1.0
    tau_end: float = 0.1
    seed: int = 7
    device: str = "cuda"
    n_family: int = 2
    label: str = ""


class TabMMini(nn.Module):
    """TabM-mini: K virtual MLPs (interleaved columns) + gating pooling + FiLM.

    Forward ``(x, fam)`` -> scalar score.  ``fam`` (optional int tensor)
    conditions the input via FiLM (per-family per-feature scale/shift); with
    ``use_film=False`` family is a plain numeric input column (без адаптеров).
    """

    def __init__(self, d_in: int, d: int = 64, k: int = 16,
                 dropout: float = 0.2, n_family: int = 2, use_film: bool = True):
        super().__init__()
        self.d_in, self.d, self.k = int(d_in), int(d), int(k)
        self.use_film = bool(use_film)
        if use_film:
            self.film = nn.Embedding(int(n_family), 2 * int(d_in))
        self.gate = nn.Linear(int(d_in), int(k))
        self.mlp1 = nn.Linear(int(d_in), int(k) * int(d))      # K experts, interleaved
        self.norm1 = nn.LayerNorm(int(d))
        self.mlp2 = nn.Linear(int(d), int(d))                  # shared per-expert block
        self.norm2 = nn.LayerNorm(int(d))
        self.head = nn.Linear(int(d), 1)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor, fam: torch.Tensor | None = None) -> torch.Tensor:
        if fam is not None and self.use_film:
            g = self.film(fam)                                  # (B, 2*d_in)
            scale, shift = g.chunk(2, dim=1)
            x = x * scale + shift
        h = torch.tanh(self.mlp1(x)).view(x.size(0), self.k, self.d)
        h = self.norm1(h)
        h = torch.tanh(self.mlp2(h.reshape(-1, self.d))).view(x.size(0), self.k, self.d)
        h = self.norm2(h)
        att = torch.softmax(self.gate(x), dim=1)                # (B, k)
        pooled = (h * att.unsqueeze(-1)).sum(1)                 # (B, d)
        pooled = self.drop(pooled)
        return self.head(pooled).squeeze(-1)


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


# ----------------------------------------------------------------------------
# objectives (ablations)
# ----------------------------------------------------------------------------
def listwise_loss(scores: torch.Tensor, cells: list[np.ndarray], tau: float = 1.0,
                  cell_w: np.ndarray | None = None) -> torch.Tensor:
    """Stage B ListNet: per-cell CE(softmax(s/τ) | softmax(−rank/τ))."""
    total = torch.zeros((), dtype=scores.dtype, device=scores.device)
    wsum = 0.0
    for wi, i in enumerate(cells):
        s = scores[i]
        rank = s.argsort(dim=0).argsort(dim=0).float()          # 0 = best
        p = torch.softmax(s / max(tau, 1e-4), dim=0)
        q = torch.softmax(-rank / max(tau, 1e-4), dim=0)
        ce = -(q * (p + 1e-12).log()).sum()
        w = float(cell_w[wi]) if cell_w is not None else 1.0
        total = total + w * ce
        wsum += w
    return total / max(wsum, 1e-12)


def spop_loss(scores: torch.Tensor, znet: torch.Tensor, cells: list[np.ndarray],
              tau: float = 1.0, cell_w: np.ndarray | None = None) -> torch.Tensor:
    """Stage C SPO+ soft-top-k proxy: −Σ_cells Σ_i softmax(s_i/τ)·z(net_R)_i.

    Differentiable surrogate of the caps book (top-cap inside family×month):
    maximise the expected within-cell z-reward of the soft selection.  The hard
    top-cap is relaxed; log-τ annealing concentrates the selection on leaders.
    """
    total = torch.zeros((), dtype=scores.dtype, device=scores.device)
    wsum = 0.0
    for wi, i in enumerate(cells):
        p = torch.softmax(scores[i] / max(tau, 1e-4), dim=0)
        w = float(cell_w[wi]) if cell_w is not None else 1.0
        total = total - w * (p * znet[i]).sum()
        wsum += w
    return total / max(wsum, 1e-12)


def tabm_objective(scores: torch.Tensor, y: torch.Tensor, znet: torch.Tensor,
                   cells: list[np.ndarray], cell_w: np.ndarray, row_w: np.ndarray,
                   cfg: TabMConfig, tau: float, single_row_idx: np.ndarray) -> torch.Tensor:
    """Combined objective for the ablations §2.6:

    * 0 'mse'      — weighted MSE on z_group(net_R) (row month-balance);
    * 1 'listwise' — ListNet over ≥2 cells (singleton rows -> small MSE);
    * 2 'spop'     — 0.5·ListNet + 0.5·SPO+ (§2.4 Stage C).
    """
    if cfg.purpose_loss == 0:
        w = torch.as_tensor(row_w, dtype=scores.dtype, device=scores.device)
        return ((scores - y) ** 2 * w).sum() / max(w.sum(), 1e-12)
    if cfg.purpose_loss == 2:
        return 0.5 * listwise_loss(scores, cells, tau, cell_w) \
            + 0.5 * spop_loss(scores, znet, cells, tau, cell_w)
    lse = listwise_loss(scores, cells, tau, cell_w)
    if single_row_idx.size:
        s = scores[single_row_idx]
        w = torch.as_tensor(row_w[single_row_idx], dtype=scores.dtype, device=scores.device)
        lse = lse + 0.5 * ((s - y[single_row_idx]) ** 2 * w).sum() / max(w.sum(), 1e-12)
    return lse


# ----------------------------------------------------------------------------
def train_tabm(X: np.ndarray, fam: np.ndarray, y: np.ndarray, znet: np.ndarray,
               cells: list[np.ndarray], cell_w: np.ndarray, row_w: np.ndarray,
               cfg: TabMConfig, single_row_idx: np.ndarray) -> TabMMini:
    """Full-batch deterministic TabM training on a fold's train block.

    Batch = the whole block (plan §2.6: batch = month×family; a full batch
    contains every cell's whole list, satisfying the listwise requirement).
    """
    use_cuda = cfg.device.startswith("cuda") and torch.cuda.is_available()
    if cfg.device.startswith("cuda") and not use_cuda:
        raise RuntimeError("E3 TabM: CUDA requested but unavailable — fail-fast (RULES §6).")
    dev = torch.device(cfg.device if use_cuda else "cpu")
    set_seed(cfg.seed)
    model = TabMMini(X.shape[1], d=cfg.d, k=cfg.k, dropout=cfg.dropout,
                     n_family=cfg.n_family, use_film=cfg.use_film).to(dev)
    model.train()

    xt = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=dev)
    famt = torch.as_tensor(np.asarray(fam, dtype=np.int64), device=dev)
    yt = torch.as_tensor(np.asarray(y, dtype=np.float32), device=dev)
    zt = torch.as_tensor(np.asarray(znet, dtype=np.float32), device=dev)
    sri = (np.asarray(single_row_idx, dtype=np.int64)
           if single_row_idx is not None and len(single_row_idx) else np.empty(0, np.int64))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(cfg.epochs))
    amp_ctx = (torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
               if dev.type == "cuda" else torch.autocast(device_type="cpu", enabled=False))

    log_t0, log_t1 = math.log(max(cfg.tau, 1e-4)), math.log(max(cfg.tau_end, 1e-4))
    for ep in range(int(cfg.epochs)):
        tau = float(math.exp(log_t0 + (log_t1 - log_t0) * ep / max(int(cfg.epochs) - 1, 1)))
        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            pred = model(xt, famt)
        pred = pred.float().flatten()
        loss = tabm_objective(pred, yt, zt, cells, cell_w, row_w, cfg, tau, sri)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
    model.eval()
    return model


def predict_tabm(model: TabMMini, X: np.ndarray, fam: np.ndarray,
                 device: str = "cuda") -> np.ndarray:
    dev = torch.device(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.eval()
    with torch.no_grad():
        xt = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=dev)
        famt = torch.as_tensor(np.asarray(fam, dtype=np.int64), device=dev)
        with (torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
              if dev.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)):
            out = model(xt, famt)
    return out.float().cpu().numpy()


__all__ = [
    "PIT_FEATURES", "MODEL_FEATURES", "DYIELD_PROXY", "X_COLS",
    "FORWARD_OR_DIAG", "BLIND_OR_COST",
    "FAMILY_ORDER", "FAM2I", "MIN_CELL_N_LIST",
    "z_group", "build_cells", "cell_month_count", "month_sample_weight",
    "TabMConfig", "TabMMini", "set_seed",
    "listwise_loss", "spop_loss", "tabm_objective",
    "train_tabm", "predict_tabm",
]
