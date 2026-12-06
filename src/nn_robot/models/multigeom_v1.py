r"""W4 -- dense touch-grid supervision over 576 geometry cells (PLAN-20261206 §4).

Red-team protocol revision ``T-20261206-04-A`` (TRIALS.md W4 block, corrected 2026-12-06):

- **No double cost count.** Decision EV does NOT use the econ ``b_net`` (already
  net of cost). Per-cell gross payoffs come from the **train-only**
  ``r_multiple`` distribution:
  ``g_win = E[r | win]`` (== k_tp by construction), ``g_loss = E[r | not-win]``
  (a mix of ``-k_sl`` and ``-1`` timeouts) and the per-row full cost is
  ``c_R = pool.cR_<k_sl>``:  ``EV = p * g_win - (1 - p) * |g_loss| - c_R``.
- **Timeout/gap pinned to ``r_multiple = -1``** (econ touch-grid convention),
  used identically across the BCE head, the pinball quantiles (diagnostics
  only -- dead for argmax), the judge frame and the EV math.
- **Eligible cell** = ``cOk_<k_sl> /\ adm_<H> /\ train_n_cost_ok >= 300``.
  Non-admitted windows (roll/expiry) are survivorship contamination; a row
  with no eligible cell is a **no-trade**.
- **Judge ranking score = EV (net R)** of the argmax cell -- ``p`` is not
  comparable across cells with base rates 0.2..0.8.
- **Per-row ``t1_ts`` (datetime64[ns])** = first-passage day-offset of the
  *selected* geometry (tp_<k_tp> -> k-th next trading day, sl_<k_sl>, else H),
  computed from the pool's own per-contract trading-day calendar.
- **``c_R_cash := cR_<k_sl>``** in the judge frame (touch-grid r_multiple has
  no exit slippage -> net = r - c_R, cost counted exactly once; ``ev_basis``
  documented).
- **Universe pinned** to ``F4 \cap pool`` on (contract_id, day, side 0/1 <-> ±1).

Model: shared MLP encoder over F4 features (+ explicit ``side`` channel and
NaN flags) with a factorized head over (k_sl, k_tp, H): 5 pinball quantiles of
``r_multiple`` + BCE ``P(y=1)`` per cell. Purged WFCV 7 folds (purge 7 /
embargo 5 trading days, by day), bf16 AMP on GPU (fp32 on CPU), 5 seeds
[7, 11, 15, 19, 23], ``au * cls_w`` weights computed on purged train only.

Determinism: seed + ``torch.use_deterministic_algorithms(True)`` + single
thread + fixed batch order; a repeat fit produces byte-identical
``state_dict`` and a repeat run byte-identical ``predictions.parquet`` (the
tests prove it on CPU). CUDA requested without a usable GPU -> hard
``RuntimeError`` (RULES section 6 -- never a silent CPU fallback).

Pure module: no I/O, no network, no secrets; all busines logic is a pure
function over dataframes/arrays.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from pydantic import BaseModel, Field

from nn_robot.backtest.first_passage import (
    H_LEVELS,
    KSL_LEVELS,
    KTP_LEVELS,
    label_for_array,
    _lvl_col,
)
from nn_robot.data.weights import average_uniqueness

logger = logging.getLogger("multigeom_v1")

QUANTILE_LEVELS_DEFAULT: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
SEEDS_DEFAULT: tuple[int, ...] = (7, 11, 15, 19, 23)

# timeout/gap r_multiple convention (TRIALS W4 #2) -- everywhere.
TIMEOUT_R = -1.0

# minimum train cost-ok count for a cell to be eligible (TRIALS W4 #4)
MIN_CELL_TRAIN_N_COST_OK = 300

# F4 core columns (never features; side is fed explicitly as a channel).
F4_CORE_COLUMNS: tuple[str, ...] = (
    "contract_id", "day", "side", "split", "y", "r_multiple", "barrier",
    "hazard",
)

KSL_IDX = tuple(range(len(KSL_LEVELS)))
KTP_IDX = tuple(range(len(KTP_LEVELS)))
H_IDX = tuple(range(len(H_LEVELS)))
N_CELLS = len(KSL_LEVELS) * len(KTP_LEVELS) * len(H_LEVELS)


def cell_grid(cell: int, n_cells: int | None = None) -> tuple[float, float, int]:
    """(k_sl, k_tp, H) of a flat cell index (lexicographic, k_sl-major)."""
    if n_cells is not None:
        assert n_cells == N_CELLS
    c = int(cell)
    if not 0 <= c < N_CELLS:
        raise ValueError(f"cell index {c} out of [0, {N_CELLS})")
    ksl = c // (len(KTP_LEVELS) * len(H_LEVELS))
    rem = c % (len(KTP_LEVELS) * len(H_LEVELS))
    ktp = rem // len(H_LEVELS)
    h = rem % len(H_LEVELS)
    return float(KSL_LEVELS[ksl]), float(KTP_LEVELS[ktp]), int(H_LEVELS[h])


def cell_index(k_sl: float, k_tp: float, h: int) -> int:
    """Inverse of :func:`cell_grid` (exact level membership required)."""
    ksl = int(KSL_LEVELS.index(k_sl))
    ktp = int(KTP_LEVELS.index(k_tp))
    hi = int(H_LEVELS.index(h))
    return (ksl * len(KTP_LEVELS) + ktp) * len(H_LEVELS) + hi


# ---------------------------------------------------------------------------
# Per-cell target resolution (touch arrays -> label convention TIMEOUT_R=-1)
# ---------------------------------------------------------------------------


class DenseTargets(NamedTuple):
    """Per-row dense targets over the grid, aligned to ``pool`` rows.

    ``r``     (n, C) float32  r_multiple per cell (TIMEOUT_R on timeout/gap)
    ``y``     (n, C) bool     y = r > 0 AND admitted (TP-first)
    ``usable``(n, C) bool     adm_<H> == 1 (window fits, no roll/expiry)
    ``t1``    (n, C) int16    first-passage day offset (1..H; H on timeout),
                              set to H on non-admitted cells (masked anyway)
    """

    r: np.ndarray
    y: np.ndarray
    usable: np.ndarray
    t1: np.ndarray


def resolve_cell(
    pool: pd.DataFrame,
    k_sl: float,
    k_tp: float,
    h: int,
    *,
    timeout_r: float = TIMEOUT_R,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve one cell over ``pool`` rows: (r, y, t1_k, usable, barrier).

    SL wins on a simultaneous touch (ADR-0002, ``label_for_array``); rows whose
    window is not admitted (``adm_<H> == 0`` -- roll/expiry or bars off the
    table) are *not usable* and carry the pinned ``timeout_r=-1``.
    """
    y, barrier, t1 = label_for_array(
        pool[_lvl_col("tp", k_tp)].to_numpy(dtype=np.int16),
        pool[_lvl_col("sl", k_sl)].to_numpy(dtype=np.int16),
        int(h),
    )
    adm = pool[_lvl_col("adm", h)].to_numpy(dtype=bool)
    win = y == 1
    r = np.where(win, float(k_tp),
                 np.where(barrier == "sl", -float(k_sl), float(timeout_r)))
    r = np.where(adm, r, float(timeout_r)).astype(np.float32)
    usable = adm.copy()
    return r, (win & adm), t1.astype(np.int16), usable, barrier


def build_dense(
    pool: pd.DataFrame,
    *,
    k_sl_levels: Sequence[float] = KSL_LEVELS,
    k_tp_levels: Sequence[float] = KTP_LEVELS,
    h_levels: Sequence[int] = H_LEVELS,
) -> DenseTargets:
    """Dense per-cell targets over ``pool`` rows (row-major, cell-major).

    Cells follow the same lexicographic order as :func:`cell_index` on the full
    grid (k_sl-major -> k_tp -> H), restricted to the passed level subsets;
    for the full level set, ``local cell j == cell_index(...)`` so the
    :func:`ev_matrix`/`decide_cells` matrices stay aligned.
    """
    ksl = tuple(float(k) for k in k_sl_levels)
    ktp = tuple(float(k) for k in k_tp_levels)
    hls = tuple(int(h) for h in h_levels)
    n = len(pool)
    C = len(ksl) * len(ktp) * len(hls)
    r = np.full((n, C), TIMEOUT_R, dtype=np.float32)
    y = np.zeros((n, C), dtype=bool)
    usable = np.zeros((n, C), dtype=bool)
    t1 = np.zeros((n, C), dtype=np.int16)
    cell = 0
    for k in ksl:
        for t in ktp:
            for hh in hls:
                r_c, y_c, t1_c, ok_c, _ = resolve_cell(pool, k, t, hh)
                r[:, cell] = r_c
                y[:, cell] = y_c
                t1[:, cell] = t1_c
                usable[:, cell] = ok_c
                cell += 1
    return DenseTargets(r=r, y=y, usable=usable, t1=t1)


# ---------------------------------------------------------------------------
# Train-only cell payoffs (the EV inputs; econ b_net is archive-only)
# ---------------------------------------------------------------------------


class CellStats(NamedTuple):
    n_cost_ok: np.ndarray      # (C,) train cost-ok count
    g_win: np.ndarray          # (C,) E[r | win]  (train-only)
    g_loss: np.ndarray         # (C,) E[r | not-win, train-only] (<= 0)
    timeout_share: np.ndarray  # (C,) P(r == TIMEOUT_R | usable, train)


def cell_stats_train(
    dense: DenseTargets, train_mask: np.ndarray, c_ok: np.ndarray,
) -> CellStats:
    """Train-only per-cell payoffs (never val/test).

    ``n_cost_ok`` (eligibility gate "train n_cost_ok >= 300", TRIALS W4 #4)
    counts train rows that are usable AND cost-ok for the cell's k_sl.  The
    payoffs ``g_win``/``g_loss``/``timeout_share`` are cost-independent market
    distributions over all usable train rows (cost is subtracted exactly once
    in ``EV``, TRIALS W4 #1).
    """
    tr = np.asarray(train_mask, dtype=bool)
    if len(tr) != dense.r.shape[0]:
        raise ValueError("train_mask must align with dense rows")
    n, C = dense.r.shape
    r = dense.r.reshape(n, C)
    y = dense.y.reshape(n, C)
    ok = dense.usable.reshape(n, C)
    cok = np.asarray(c_ok, dtype=bool)
    if cok.shape != (n, C):
        raise ValueError(f"c_ok must be (n, C) = {(n, C)}, got {cok.shape}")
    train = ok & tr[:, None]
    n_ok = (train & cok).sum(axis=0).astype(np.float64)
    wins = train & (y & (r > 0))
    n_w = wins.sum(axis=0)
    g_win = np.zeros(C, dtype=np.float64)
    np.divide((r * wins).sum(axis=0), n_w, out=g_win, where=n_w > 0)
    nonwin = train & ~(y & (r > 0))
    n_nw = nonwin.sum(axis=0)
    g_loss = np.zeros(C, dtype=np.float64)
    np.divide((r * nonwin).sum(axis=0), n_nw, out=g_loss, where=n_nw > 0)
    to = train & (r <= TIMEOUT_R + 1e-9) & ~wins
    timeout_share = np.divide(to.sum(axis=0).astype(np.float64), n_ok,
                              out=np.zeros(C, dtype=np.float64), where=n_ok > 0)
    g_win[g_win == 0.0] = np.nan  # no wins -> cell unusable for decisions
    return CellStats(n_cost_ok=n_ok, g_win=g_win, g_loss=g_loss,
                     timeout_share=timeout_share)


# ---------------------------------------------------------------------------
# Decision (argmax EV over eligible cells; score = EV, not p)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionResult:
    cell: np.ndarray       # (n,) int64 argmax cell (>=0) or -1 (no-trade)
    ev: np.ndarray         # (n,) float64 EV_hat net R of the argmax cell
    p: np.ndarray          # (n,) float64 P(y=1 | cell) of the argmax cell
    k_sl: np.ndarray       # (n,) float64
    k_tp: np.ndarray       # (n,) float64
    h: np.ndarray          # (n,) int64
    n_eligible: np.ndarray  # (n,) int64 number of eligible cells per row


def ev_matrix(
    p_mat: np.ndarray,
    stats: CellStats,
    c_r: np.ndarray,
    c_ok: np.ndarray,
    adm: np.ndarray,
    *,
    min_train_n: int = MIN_CELL_TRAIN_N_COST_OK,
) -> np.ndarray:
    """(n, C) EV_hat = p*g_win - (1-p)*|g_loss| - c_R over eligible cells.

    Eligible cell = ``c_ok /\\ adm /\\ train_n_cost_ok >= min_train_n`` and
    finite ``p``/``g_win``/``g_loss`` (TRIALS W4 #3).  Ineligible cells are
    ``-inf`` (never argmax candidates).  ``c_r`` is the **(n, C)** full cost:
    ``cR_<k_sl of cell c>`` per row (1-D is replicated as a convenience for
    tests only, NOT semantically correct when costs vary across k_sl).
    """
    p_mat = np.asarray(p_mat, dtype=np.float64)
    n, C = p_mat.shape
    c_r = np.asarray(c_r, dtype=np.float64)
    if c_r.ndim == 1:
        c_r = np.repeat(c_r[:, None], C, axis=1)
    elif c_r.shape != (n, C):
        raise ValueError(f"c_r must be (n, C) = {(n, C)}, got {c_r.shape}")
    c_ok = np.asarray(c_ok, dtype=bool)
    adm = np.asarray(adm, dtype=bool)
    ev = np.full((n, C), -np.inf, dtype=np.float64)
    elig = (c_ok & adm
            & (stats.n_cost_ok[None, :] >= min_train_n)
            & np.isfinite(p_mat)
            & np.isfinite(stats.g_win[None, :])
            & np.isfinite(stats.g_loss[None, :]))
    if int(elig.sum()) > 0:
        rows, cols = np.nonzero(elig)
        ev[rows, cols] = (
            p_mat[rows, cols] * stats.g_win[cols]
            - (1.0 - p_mat[rows, cols]) * np.abs(stats.g_loss[cols])
            - c_r[rows, cols])
    return ev


def decide_cells(
    p_mat: np.ndarray,
    stats: CellStats,
    c_r: np.ndarray,
    c_ok: np.ndarray,
    adm: np.ndarray,
    *,
    min_train_n: int = MIN_CELL_TRAIN_N_COST_OK,
) -> DecisionResult:
    """Per-row ``argmax`` of the EV_hat matrix; score = EV (net R), not ``p``.

    Rows with no eligible cell are **no-trade** (cell = -1, ev/p = NaN).
    """
    ev = ev_matrix(p_mat, stats, c_r, c_ok, adm, min_train_n=min_train_n)
    n, C = ev.shape
    elig = np.isfinite(ev) & (ev > -np.inf)
    has_any = elig.any(axis=1)
    arg = np.full(n, -1, dtype=np.int64)
    ev_of_arg = np.full(n, np.nan, dtype=np.float64)
    p_of_arg = np.full(n, np.nan, dtype=np.float64)
    if has_any.any():
        ev_safe = np.where(elig, ev, -np.inf)
        argm = np.argmax(ev_safe[has_any], axis=1)
        arg[has_any] = argm
        rows = np.flatnonzero(has_any)
        ev_of_arg[has_any] = ev[rows, argm]
        p_of_arg[has_any] = np.asarray(p_mat, dtype=np.float64)[rows, argm]
    ksl_a = np.full(n, np.nan, dtype=np.float64)
    ktp_a = np.full(n, np.nan, dtype=np.float64)
    h_a = np.full(n, -1, dtype=np.int64)
    ok_rows = arg >= 0
    if ok_rows.any():
        ks = np.empty(int(ok_rows.sum()), dtype=np.float64)
        kt = np.empty(int(ok_rows.sum()), dtype=np.float64)
        hv = np.empty(int(ok_rows.sum()), dtype=np.int64)
        for j, c in enumerate(arg[ok_rows]):
            ks[j], kt[j], hv[j] = cell_grid(int(c))
        ksl_a[ok_rows], ktp_a[ok_rows] = ks, kt
        h_a[ok_rows] = hv
    return DecisionResult(cell=arg, ev=ev_of_arg, p=p_of_arg,
                          k_sl=ksl_a, k_tp=ktp_a, h=h_a,
                          n_eligible=elig.sum(axis=1).astype(np.int64))


# ---------------------------------------------------------------------------
# Per-contract trading-day calendar (pool-based, for t1 -> datetime64[ns])
# ---------------------------------------------------------------------------


def contract_calendar(pool: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-contract sorted unique decision days (ns) from the pool front rows."""
    out: dict[str, np.ndarray] = {}
    for cid, g in pool.groupby(pool["contract_id"].astype(str), sort=False):
        days = pd.to_datetime(g["day"], errors="coerce").dt.normalize()
        out[str(cid)] = np.unique(days.to_numpy(dtype="datetime64[ns]"))
    return out


def t1_matrix(
    dense: DenseTargets,
    day_ns: np.ndarray,
    contract_ids: Sequence[str],
    calendar: dict[str, np.ndarray],
    *,
    fallback_cal_days_per_offset: float = 2.0,
) -> np.ndarray:
    """(n, C) ``datetime64[ns]`` first-passage exits for every cell.

    Exit = k-th next trading day of *the same contract* on the pool's own
    front calendar (the exact days that define ``day``), ``k = dense.t1``
    (1..H; H on timeout).  When the k-th next day falls past the calendar's
    end (last ~H rows of a contract) or the day is absent, falls back to a
    conservative calendar shift ``day + round(k * fallback_cal_days_per_offset)``
    (>= real stretch -- releases later, capacity-conservative).  Pure and
    deterministic; vectorised per contract (no per-row Python loop).
    """
    t1 = np.asarray(dense.t1, dtype=np.int64)
    if t1.ndim != 2:
        raise ValueError(f"dense.t1 must be (n, C), got {t1.shape}")
    n, C = t1.shape
    day = np.asarray(day_ns, dtype="datetime64[ns]")
    if len(day) != n:
        raise ValueError("day_ns must align with dense rows")
    ids = np.asarray([str(c) for c in contract_ids])
    if len(ids) != n:
        raise ValueError("contract_ids must align with dense rows")
    fallback_mult = int(round(float(fallback_cal_days_per_offset))) or 1
    out = np.zeros((n, C), dtype="datetime64[ns]")
    # group row ids per contract, preserving original row order
    order = np.argsort(ids, kind="stable")
    unique, starts, counts = np.unique(ids[order], return_index=True,
                                       return_counts=True)
    for start, count, cid in zip(starts, counts, unique):
        rows = order[start:start + count]
        cal = calendar.get(str(cid))
        if cal is None or len(cal) == 0:
            out[rows] = day[rows, None] + (
                t1[rows] * fallback_mult).astype("timedelta64[D]")
            continue
        dr = day[rows]
        pos = np.searchsorted(cal, dr, side="left")
        exact = (pos < len(cal)) & (cal[np.clip(pos, 0, len(cal) - 1)] == dr)
        k = t1[rows]                       # (m, C)
        idx = pos[:, None] + k             # (m, C)
        valid = exact[:, None] & (idx < len(cal))
        exit_ = cal[np.clip(idx, 0, len(cal) - 1)]
        fall = dr[:, None] + (k * fallback_mult).astype("timedelta64[D]")
        out[rows] = np.where(valid, exit_, fall)
    return out


def t1_datetime(
    day_ns: np.ndarray,
    t1_k: np.ndarray,
    contract_ids: Sequence[str],
    calendar: dict[str, np.ndarray],
    *,
    fallback_cal_days_per_offset: float = 2.0,
) -> np.ndarray:
    """1-D ``datetime64[ns]`` exit for one per-row offset (column of
    :func:`t1_matrix`); same semantics and fallback rule."""
    dummy = DenseTargets(r=np.zeros((len(day_ns), 1), dtype=np.float32),
                         y=np.zeros((len(day_ns), 1), dtype=bool),
                         usable=np.ones((len(day_ns), 1), dtype=bool),
                         t1=np.asarray(t1_k, dtype=np.int64).reshape(-1, 1))
    return t1_matrix(dummy, day_ns, contract_ids, calendar,
                     fallback_cal_days_per_offset=fallback_cal_days_per_offset)[:, 0]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class WalkForwardConfig(BaseModel):
    folds: int = 7
    purge_trading_days: int = 7
    embargo_trading_days: int = 5
    min_train_fraction: float = 0.10
    require_used_folds: int = 6


class MultiGeomConfig(BaseModel):
    """Whole ``multigeom`` block of configs/train_multigeom.yaml."""

    # --- architecture ---
    hidden_dims: tuple[int, ...] = (256,)
    embedding_dim: int = 128
    dropout: float = 0.15
    # --- training ---
    max_epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    early_stopping_rounds: int = 5
    early_stopping_eval_frac: float = 0.15
    # --- hardware / determinism ---
    device: str = "cuda"
    amp_bf16: bool = True
    use_deterministic_algorithms: bool = True
    # --- ensemble ---
    seeds: tuple[int, ...] = SEEDS_DEFAULT
    # --- head / loss ---
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS_DEFAULT
    use_sample_weights: bool = True
    y_pos_weight: float | None = None
    head_weights: dict[str, float] = Field(default_factory=dict)
    include_na_flags: bool = True
    # --- decision (TRIALS W4 #4/#5) ---
    min_cell_train_n_cost_ok: int = MIN_CELL_TRAIN_N_COST_OK
    max_cost_r: float = 0.10
    # --- WFCV ---
    walk_forward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)


# ---------------------------------------------------------------------------
# Encoder + factorized head
# ---------------------------------------------------------------------------


def pinball_loss(pred: torch.Tensor, target: torch.Tensor,
                 tau: torch.Tensor) -> torch.Tensor:
    """Quantile (pinball) loss per (sample, cell, tau)-element, unweighted."""
    diff = target.unsqueeze(-1) - pred          # (B, C, nq)
    loss = torch.where(diff >= 0, tau * diff, (tau - 1.0) * diff)
    return loss


class MultiGeomNet(nn.Module):
    """Shared encoder + factorized (k_sl, k_tp, H) head.

    ``heads_out = n_cells * (n_quantiles + 1)``; the last ``n_cells`` logits
    are the BCE P(y=1) per cell, the rest the pinball quantiles (diagnostics).
    """

    def __init__(
        self,
        n_features: int,
        n_cells: int = N_CELLS,
        hidden_dims: Sequence[int] = (256,),
        embedding_dim: int = 128,
        dropout: float = 0.15,
        n_quantiles: int = len(QUANTILE_LEVELS_DEFAULT),
    ) -> None:
        super().__init__()
        dims = [int(n_features), *[int(d) for d in hidden_dims], int(embedding_dim)]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.ReLU(inplace=False))
                layers.append(nn.Dropout(float(dropout)))
        self.encoder = nn.Sequential(*layers)
        self.n_cells = int(n_cells)
        self.n_quantiles = int(n_quantiles)
        self.head = nn.Linear(int(embedding_dim), n_cells * (n_quantiles + 1))
        self._reset()

    def _reset(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (quantiles (B, C, nq), p_logits (B, C))."""
        z = self.encoder(x)
        logits = self.head(z)
        B = int(x.shape[0])
        C = self.n_cells
        q = logits[..., : C * self.n_quantiles].view(B, C, self.n_quantiles)
        p_logits = logits[..., C * self.n_quantiles:].view(B, C)
        return q, p_logits


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


class MultiGeomLossInput(NamedTuple):
    q: torch.Tensor
    p_logits: torch.Tensor
    r: torch.Tensor          # (B, C) float32 target r_multiple
    y: torch.Tensor          # (B, C) 0/1 BCE target
    w: torch.Tensor          # (B, C) au*cls_w (0 on unusable / non-train)
    tau: torch.Tensor        # (nq,)


def multigeom_loss(inp: MultiGeomLossInput,
                   head_weights: dict[str, float] | None = None) -> torch.Tensor:
    """Weighted pinball + BCE, averaged over usable (w > 0) entries.

    Quantiles are diagnostics only (dead for argmax -- documented); both losses
    train on the pinned r/targets (timeout/gap r = -1).
    """
    q, p_logits, r, y, w, tau = inp
    wsum = w.sum().clamp_min(1.0)
    ql = pinball_loss(q, r, tau)                    # (B, C, nq)
    qloss = (ql * w.unsqueeze(-1)).sum() / wsum
    bce = F.binary_cross_entropy_with_logits(p_logits, y, reduction="none")
    bloss = (bce * w).sum() / wsum
    hw = head_weights or {}
    return hw.get("pinball", 1.0) * qloss + hw.get("bce", 1.0) * bloss


# ---------------------------------------------------------------------------
# Train preprocessor (train-fit median/zscore + per-feature NaN flags)
# ---------------------------------------------------------------------------


class FeatureScaler:
    """Median-impute + z-score (train stats) + per-feature ``*_isna`` flags.

    Pure and deterministic; ``fit`` consumes only the train block.
    """

    def __init__(self, include_na_flags: bool = True) -> None:
        self.include_na_flags = bool(include_na_flags)
        self.median_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.cols_: list[str] = []

    def fit(self, x: np.ndarray, cols: Sequence[str]) -> "FeatureScaler":
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"scaler needs 2-D input, got {x.shape}")
        self.cols_ = list(cols)
        with np.errstate(invalid="ignore", divide="ignore"):
            med = np.nanmedian(x, axis=0)
            std = np.nanstd(x, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
        self.median_, self.std_ = med, std
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler.transform before fit()")
        x = np.asarray(x, dtype=np.float64)
        z = (x - self.median_) / self.std_
        z = np.where(np.isfinite(z), z, 0.0)
        if self.include_na_flags:
            fl = np.isnan(x).astype(np.float64)
            return np.concatenate([z, fl], axis=1)
        return z

    @property
    def n_out(self) -> int:
        n = int(len(self.cols_))
        return n + n if self.include_na_flags else n


# ---------------------------------------------------------------------------
# Purged walk-forward folds (row-level, by decision day; per-cell purge later)
# ---------------------------------------------------------------------------


def purged_wfcv_folds(
    days: np.ndarray,
    t1_days: np.ndarray,
    *,
    folds: int = 7,
    purge: int = 7,
    embargo: int = 5,
    min_train_fraction: float = 0.10,
) -> list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    """Purged expanding WFCV over train days (mirror of ``wf_cv_folds_v2``).

    ``days``/``t1_days`` are ``datetime64[ns]`` arrays (all rows of the
    segment-subset being folded).  ``purge`` removes (a) rows whose decision
    day is within the last ``purge`` trading days before an eval block and
    (b) rows whose ``t1_days >= boundary``; ``embargo`` drops the first
    ``embargo`` trading days of each eval block.  Returns
    ``[(train_mask, eval_mask, info), ...]`` with masks aligned to the input.
    """
    n = len(days)
    days = np.asarray(pd.to_datetime(days).values, dtype="datetime64[ns]")
    t1 = np.asarray(pd.to_datetime(t1_days).values, dtype="datetime64[ns]")
    train_days = np.unique(days)
    n_days = int(len(train_days))
    folds = int(folds)
    if n_days < folds + 1:
        raise ValueError(f"too few trading days ({n_days}) for {folds} folds")
    if not 0.0 < float(min_train_fraction) <= 1.0:
        raise ValueError("min_train_fraction must be in (0, 1]")
    c = np.array([int(round(n_days * j / (folds + 1)))
                  for j in range(folds + 2)], dtype=np.int64)
    c = np.maximum(np.minimum(c, n_days), 1)
    for j in range(1, len(c)):
        c[j] = max(int(c[j]), int(c[j - 1]) + 1)
    c[-1] = n_days

    ord_ = np.searchsorted(train_days, days)
    is_train_day = (ord_ < n_days) & (train_days[np.clip(ord_, 0, n_days - 1)] == days)
    t1_ord = np.searchsorted(train_days, t1)
    min_days = float(min_train_fraction) * n_days
    out: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    for k in range(folds):
        lo = int(c[k + 1])          # first day of eval block k
        hi = int(c[k + 2])
        base_train = is_train_day & (ord_ < lo)
        purge_cross = t1_ord >= lo
        purge_window = ord_ >= max(0, lo - purge)
        train_mask = base_train & ~purge_cross & ~purge_window
        eval_mask = is_train_day & (ord_ >= lo) & (ord_ < hi)
        if embargo > 0:
            eval_mask = eval_mask & ~((ord_ >= lo) & (ord_ < lo + embargo))
        n_train_days = int(len(np.unique(days[train_mask])))
        used = n_train_days >= min_days
        out.append((train_mask, eval_mask, {
            "fold": k, "lo_ord": lo, "hi_ord": hi, "used": used,
            "n_train_days": n_train_days, "n_eval_rows": int(eval_mask.sum()),
        }))
    return out


# ---------------------------------------------------------------------------
# Weights (au * cls_w, purged-train-only, per cell)
# ---------------------------------------------------------------------------


def cell_weights(
    dense: DenseTargets,
    train_mask: np.ndarray,
    t0_ns: np.ndarray,
    t1_ns_mat: np.ndarray,
) -> np.ndarray:
    """(n, C) float32 ``au * cls_w`` per cell on purged train only.

    ``au`` = average uniqueness of the cell's alive first-passage windows on
    usable train rows; ``cls_w = n_neg / n_pos`` per cell (E1 convention).
    Weights are 0 on unusable cells and non-train rows.  ``t0_ns`` = decision
    datetimes, ``t1_ns_mat`` = **(n, C)** first-passage exits per cell
    (:func:`t1_matrix`).  Pure, deterministic.
    """
    tr = np.asarray(train_mask, dtype=bool)
    if len(tr) != dense.r.shape[0]:
        raise ValueError("train_mask must align with dense rows")
    n, C = dense.r.shape
    w = np.zeros((n, C), dtype=np.float32)
    t0 = np.asarray(t0_ns, dtype="datetime64[ns]")
    t1m = np.asarray(t1_ns_mat, dtype="datetime64[ns]")
    if t1m.ndim != 2 or t1m.shape != (n, C):
        raise ValueError(f"t1_ns_mat must be (n, C) = {(n, C)}, got {t1m.shape}")
    usable = dense.usable.reshape(n, C)
    y = dense.y.reshape(n, C)
    for c in range(C):
        m = tr & usable[:, c]
        if not m.any():
            continue
        n_pos = int(y[m, c].sum())
        n_neg = int((~y[m, c]).sum())
        cls_w = float(n_neg / n_pos) if n_pos > 0 else 1.0
        t1c = t1m[m, c]
        au = average_uniqueness(pd.DataFrame({
            "t0": t0[m],
            "t1": np.maximum(t1c, t0[m] + np.timedelta64(1, "h")),
        }))
        w[m, c] = np.asarray(au, dtype=np.float32) * np.float32(cls_w)
    return w


# ---------------------------------------------------------------------------
# Tiny synthetic pool (tests / smoke)
# ---------------------------------------------------------------------------


def synthetic_multigeom_pool(
    n_rows: int = 40,
    rng_seed: int = 7,
) -> pd.DataFrame:
    """A small deterministic pool with the exact W4 column layout.

    Grid: k_sl (1.0, 2.0) x k_tp (1.5, 3.0) x H (5, 10) = 8 cells.  Touch days
    are set so that known cells resolve to known labels (used by the unit
    tests to check the label convention).
    """
    rng = np.random.default_rng(rng_seed)
    ksl = (1.0, 2.0)
    ktp = (1.5, 3.0)
    hls = (5, 10)
    rows: list[dict[str, Any]] = []
    base = pd.Timestamp("2020-01-06")
    days = pd.date_range(base, periods=n_rows, freq="B")
    assets = [f"A{i % 3}" for i in range(n_rows)]
    for i in range(n_rows):
        cid = f"C{i % 5}"
        side = 1 if i % 2 == 0 else -1
        entry = 100.0
        atr = 0.02
        row = {
            "contract_id": cid, "day": days[i], "side": side,
            "asset": assets[i],
            "segment": ("train" if i < int(0.6 * n_rows)
                        else "val" if i < int(0.8 * n_rows) else "test"),
            "entry": entry, "atr_pct": atr, "horizon": 60, "i": i,
        }
        for k in ktp:
            row[_lvl_col("tp", k)] = np.int16(2 if k == 1.5 else 20)
        for k in ksl:
            row[_lvl_col("sl", k)] = np.int16(1 if k == 1.0 else 4)
        for hh in hls:
            row[_lvl_col("adm", hh)] = np.int8(1)
        for k in ksl:
            row[f"cR_{k:.2f}"] = 0.05
            row[f"cOk_{k:.2f}"] = True
        row[_lvl_col("tp", 1.65)] = np.int16(2)
        row[_lvl_col("sl", 1.0)] = np.int16(1)
        row["adm_30"] = np.int8(1)
        y, _, t1 = label_for_array(
            np.asarray([2], dtype=np.int16), np.asarray([1], dtype=np.int16), 30)
        row["y_control"] = y[0]
        row["barrier_control"] = "sl"
        row["t1_control"] = t1[0]
        rows.append(row)
    return pd.DataFrame(rows)


def synthetic_f4_frame(pool: pd.DataFrame, n_features: int = 12) -> pd.DataFrame:
    """Synthetic F4-shape frame aligned to ``pool`` rows (side 0/1)."""
    side = pool["side"].map({1: 1, -1: 0}).astype(np.int64)
    out = pd.DataFrame({
        "contract_id": pool["contract_id"].astype(str),
        "day": pd.to_datetime(pool["day"]).dt.normalize().to_numpy(
            dtype="datetime64[ns]"),
        "side": side.values,
        "split": pool["segment"].astype(str),
        "y": pool["y_control"].astype(np.int64),
        "r_multiple": np.where(pool["y_control"] == 1, 1.65, -1.0),
        "barrier": pool["barrier_control"],
        "hazard": 0,
    })
    rng = np.random.default_rng(123)
    for j in range(n_features):
        out[f"fx{j}"] = rng.normal(0.0, 1.0, len(out)) + 0.2 * pool["side"]
    return out


# ---------------------------------------------------------------------------
# Device / determinism / fit loop
# ---------------------------------------------------------------------------


def resolve_device(device: str) -> torch.device:
    """Resolve the compute device; ``cuda`` without a GPU is a HARD failure
    (RULES section 6 -- never a silent CPU fallback)."""
    device = str(device).lower()
    if device in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "config requests device='cuda' but torch.cuda.is_available() "
                "is False -- fail-fast, no CPU fallback (RULES 6)")
        return torch.device("cuda")
    if device in ("cpu",):
        return torch.device("cpu")
    raise ValueError(f"unknown device: {device!r}")


def set_determinism(seed: int) -> None:
    """Deterministic torch/numpy seed + algorithm guards (D2 pattern)."""
    int(seed)
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(n_features: int, cfg: MultiGeomConfig) -> MultiGeomNet:
    return MultiGeomNet(
        n_features=int(n_features), hidden_dims=tuple(cfg.hidden_dims),
        embedding_dim=int(cfg.embedding_dim), dropout=float(cfg.dropout),
        n_quantiles=len(tuple(cfg.quantile_levels)))


def fit_single(
    model: MultiGeomNet,
    x: np.ndarray,
    w: np.ndarray,
    r: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    cfg: MultiGeomConfig,
    device: torch.device,
) -> MultiGeomNet:
    """Deterministic fixed-epoch AdamW fit on ``train_idx`` rows.

    Batches iterate a fixed contiguous order of the (sorted) train indices;
    every row/column consumed once per epoch.  bf16 autocast on CUDA only.
    Returns the trained model (in eval-ready state).
    """
    if not np.isfinite(x[train_idx]).all():
        # scaler already imputes; guard the contract
        raise ValueError("x contains non-finite values on train rows")
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr),
                            weight_decay=float(cfg.weight_decay))
    xt = torch.from_numpy(x.astype(np.float32)).to(device)
    w_t = torch.from_numpy(w.astype(np.float32)).to(device)
    r_t = torch.from_numpy(r.astype(np.float32)).to(device)
    y_t = torch.from_numpy(y.astype(np.float32)).to(device)
    idx = np.sort(np.asarray(train_idx, dtype=np.int64))
    bs = int(cfg.batch_size)
    tau = torch.as_tensor(list(tuple(cfg.quantile_levels)), dtype=torch.float32,
                          device=device)
    hw = dict(cfg.head_weights or {})
    dtype = torch.bfloat16 if (cfg.amp_bf16 and device.type == "cuda") else None
    autocast = torch.autocast(device_type=device.type, dtype=dtype)
    for _epoch in range(int(cfg.max_epochs)):
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            with autocast:
                q, p_logits = model(xt[b])
                loss = multigeom_loss(MultiGeomLossInput(
                    q=q, p_logits=p_logits, r=r_t[b], y=y_t[b],
                    w=w_t[b], tau=tau), head_weights=hw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_p(
    model: MultiGeomNet,
    x: np.ndarray,
    cfg: MultiGeomConfig,
    device: torch.device,
) -> np.ndarray:
    """(n, C) ensemble member P(y=1 | cell) via sigmoid(head[:, ktp-major])."""
    model.to(device)
    model.eval()
    xt = torch.from_numpy(x.astype(np.float32)).to(device)
    bs = int(cfg.batch_size)
    dtype = torch.bfloat16 if (cfg.amp_bf16 and device.type == "cuda") else None
    autocast = torch.autocast(device_type=device.type, dtype=dtype)
    outs: list[np.ndarray] = []
    with autocast:
        for s in range(0, len(xt), bs):
            _q, p_logits = model(xt[s:s + bs])
            outs.append(torch.sigmoid(p_logits).float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def _aupr(y: np.ndarray, score: np.ndarray) -> float:
    """Average precision (PR-AUC) of ``score`` against binary ``y`` (pure)."""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=float)
    n = len(y)
    if int(y.sum()) == 0 or int(y.sum()) == n:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y.sum()), 1)
    # step integration over sorted recall
    prec_at = np.concatenate([[1.0], precision])
    rec_at = np.concatenate([[0.0], recall])
    return float(np.sum((rec_at[1:] - rec_at[:-1]) * prec_at[1:]))


class WfcvResult(NamedTuple):
    aucpr_per_seed: list[float]     # per-seed mean PR-AUC over used folds
    used_folds: int
    n_folds: int
    fold_info: list[dict[str, Any]]
    oof_p_control: np.ndarray | None  # (n_train,) ensemble-mean OOF P on control


def run_wfcv_diagnostic(
    x: np.ndarray,
    w: np.ndarray,
    r: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    day_ns: np.ndarray,
    t1_ns: np.ndarray,
    cfg: MultiGeomConfig,
    device: torch.device,
    control_cell: int,
) -> WfcvResult:
    """Purged WFCV diagnostic over train days (7 folds / purge 7 / embargo 5).

    Per fold and seed: fit on the purged train block, predict the eval block,
    PR-AUC of P(y=1 | control_cell) vs the control-cell label.  Diagnostic only
    -- the judge/decision uses the final full-train refit.  ``require_used_folds``
    folds must be usable (else hard failure, D1 MED-4 pattern).
    """
    train_idx = np.asarray(train_idx, dtype=np.int64)
    yc = y[train_idx, control_cell]
    folds = purged_wfcv_folds(
        day_ns[train_idx], t1_ns[train_idx],
        folds=int(cfg.walk_forward.folds),
        purge=int(cfg.walk_forward.purge_trading_days),
        embargo=int(cfg.walk_forward.embargo_trading_days),
        min_train_fraction=float(cfg.walk_forward.min_train_fraction))
    require = int(cfg.walk_forward.require_used_folds)
    n_used = sum(1 for _tr, _ev, info in folds if info["used"])
    if n_used < require:
        raise ValueError(
            f"WFCV used folds {n_used} < require_used_folds={require} "
            f"({len(folds)} folds) -- model underpowered, fail-fast (D1 MED-4)")
    per_seed: list[float] = []
    for seed in tuple(cfg.seeds):
        set_determinism(int(seed))
        aps: list[float] = []
        for tr_mask, ev_mask, info in folds:
            if not info["used"]:
                continue
            model = build_model(x.shape[1], cfg)
            fit_single(model, x, w, r, y,
                       train_idx[np.flatnonzero(tr_mask)], cfg, device)
            # fold masks are booleans over the TRAIN slice -> translate to
            # absolute row indices before touching the full-population arrays
            ev_abs = train_idx[np.flatnonzero(ev_mask)]
            p = predict_p(model, x[ev_abs], cfg, device)
            aps.append(_aupr(yc[ev_mask], p[:, control_cell]))
        per_seed.append(float(np.nanmean(aps)) if aps else float("nan"))
    info_out = [dict(info) for _tr, _ev, info in folds]
    return WfcvResult(aucpr_per_seed=per_seed, used_folds=n_used,
                      n_folds=len(folds), fold_info=info_out, oof_p_control=None)


def fit_refit_ensemble(
    x: np.ndarray,
    w: np.ndarray,
    r: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    cfg: MultiGeomConfig,
    device: torch.device,
) -> list[np.ndarray]:
    """Per-seed full-train refit; returns list of (n, C) P(y=1) matrices."""
    train_idx = np.asarray(train_idx, dtype=np.int64)
    out: list[np.ndarray] = []
    for seed in tuple(cfg.seeds):
        set_determinism(int(seed))
        model = build_model(x.shape[1], cfg)
        fit_single(model, x, w, r, y, train_idx, cfg, device)
        p = predict_p(model, x, cfg, device)
        if not (np.isfinite(p).all() and (1e-9 <= p).all() and (p <= 1.0 + 1e-9).all()):
            raise ValueError(f"seed {seed}: non-finite/out-of-range P(y=1)")
        out.append(p)
    return out


__all__ = [
    "N_CELLS", "TIMEOUT_R", "MIN_CELL_TRAIN_N_COST_OK",
    "F4_CORE_COLUMNS", "QUANTILE_LEVELS_DEFAULT", "SEEDS_DEFAULT",
    "cell_grid", "cell_index", "resolve_cell", "build_dense",
    "DenseTargets", "CellStats", "cell_stats_train",
    "DecisionResult", "ev_matrix", "decide_cells",
    "contract_calendar", "t1_matrix", "t1_datetime",
    "WalkForwardConfig", "MultiGeomConfig",
    "pinball_loss", "MultiGeomNet", "MultiGeomLossInput", "multigeom_loss",
    "FeatureScaler", "purged_wfcv_folds", "cell_weights",
    "resolve_device", "set_determinism", "build_model", "fit_single",
    "predict_p", "_aupr", "WfcvResult", "run_wfcv_diagnostic",
    "fit_refit_ensemble",
    "synthetic_multigeom_pool", "synthetic_f4_frame",
]
