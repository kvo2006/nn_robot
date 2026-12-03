"""D2 -- dilated causal TCN over per-contract daily decision sequences
(PLAN-20261202 section 5 D2 / section 7 P6).

Spec (P6, must):

- *Input*: for each row ``(contract_id, day D)`` the sequence of the last
  ``W`` decision days of that contract **strictly before** ``D``; the channels
  are the exact D1 feature set of the F3 store (resolved from the F3 manifest,
  never hardcoded) minus the identity/target/split/weight columns and minus
  ``c_R``/``cost_ok`` (``feature_meta_excluded`` in ``configs/train_d1.yaml``).
  The builder is PIT: a row of day ``D`` never sees day ``D``'s own row nor any
  day ``>= D`` (no-lookahead, asserted on concrete dates by the tests).
- *Architecture*: ``blocks`` (default 7) dilated causal conv blocks,
  ``d_model 128``, kernel 3, residual + LayerNorm + dropout 0.15; bf16 AMP on
  GPU (fp32 on CPU); total parameters < 2M (asserted in tests).
- *Multi-task heads* on the final window hidden state: ``y`` (BCE with
  ``pos_weight`` from train), ``r_multiple`` (Huber), ``barrier`` (CE-3:
  tp/sl/time), ``time_to_barrier`` (discrete-time hazard on ``hazard_bins``).
- *Seeds*: ``cfg.seeds`` (default 5); ensemble = mean probability over seeds,
  ``p_std`` = std across seeds written as an extra column in the predictions.
- *Validation*: purged expanding WFCV over train days (reuses
  ``wf_cv_folds_v2``: purge = H = 7, embargo = 5, >= 6 used folds asserted by
  ``require_used_folds``); fits are train-only; threshold/calibration on val;
  test is a single power-check only, never selection. Output follows the T0
  contract (``PREDICTIONS_SCHEMA_V2`` + ``p_std``) plus the SHA256.

The whole E1 cost / calibration / threshold machinery (``attach_costs_v2``,
``conditional_returns``, ``select_threshold_v2``, ``fit_calibration``) is
reused so a D2 artifact is a drop-in for the metric judge and keeps the RULES
``single code`` rule.

Determinism: data building is numpy (no RNG); every torch fit sets the seed
and ``torch.use_deterministic_algorithms(True)`` and runs with a fixed batch
order and a single thread, so a repeat fit produces byte-identical weights
(``state_dict`` SHA256 is recorded) and a repeat ensemble run byte-identical
``predictions.parquet`` (proven by the tests / CPU smoke).

Pure module: no I/O, no config-file reads, no network, no tokens; CUDA is the
default training device with a hard fail-fast when requested but unavailable
(RULES 6 -- never a silent CPU fallback).
"""
from __future__ import annotations

import hashlib
import logging
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Iterator, NamedTuple, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from pydantic import BaseModel, Field

from nn_robot.models.baselines import (
    CalibrationConfig,
    fit_calibration,
    pr_auc,
)
from nn_robot.models.gbdt_v2 import (
    META_EXCLUDED_V2,
    PREDICTIONS_SCHEMA_V2,
    BaselinesV2Config,
    ThresholdResultV2,
    ThresholdV2Config,
    WfCvV2Config,
    always_long_metrics,
    attach_costs_v2,
    conditional_returns,
    ev_score,
    prediction_frame,
    random_precision_series,
    sample_weight_v2,
    segment_calibration,
    select_threshold_v2,
    wf_cv_folds_v2,
)
from nn_robot.models.trees_v3 import (
    feature_columns_v3,
    synthetic_f3_frame,
)

logger = logging.getLogger("tcn_v3")

#: The 3 ``barrier`` outcome classes of the frozen labels (F3 store column).
BARRIER_ORDER: tuple[str, ...] = ("sl", "time", "tp")

#: T0 contract + the seed-ensemble uncertainty column (``p_std``).
PREDICTIONS_SCHEMA_TCN: list[str] = [*PREDICTIONS_SCHEMA_V2, "p_std"]

#: Extra F3 served columns that are label/meta config and must never become
#: TCN features (subset not covered by ``META_EXCLUDED_V2``; defense-in-depth,
#: the feature resolution from the manifest never contains them anyway).
TCN_EXTRA_EXCLUDED: frozenset[str] = frozenset({
    "tp", "fill_price", "k_sl", "k_tp", "h",
})

_cuda_cache: bool | None = None


def cuda_available_torch() -> bool:
    """True iff ``torch.cuda`` is available *and* usable on this machine."""
    global _cuda_cache
    if _cuda_cache is None:
        try:
            _cuda_cache = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
        except Exception:
            _cuda_cache = False
    return bool(_cuda_cache)


def resolve_device(cfg_device: str) -> str:
    """Normalize a config device string; fail-fast on a missing CUDA (RULES 6).

    ``cuda`` requested without a usable GPU raises ``RuntimeError`` -- never a
    silent CPU fallback. ``cpu`` is explicit and allowed (tests / smoke).
    """
    d = str(cfg_device).strip().lower()
    if d.startswith("cuda"):
        if not cuda_available_torch():
            raise RuntimeError(
                "TCN device='cuda' requested but CUDA is not available "
                "(RULES section 6); refusing a silent CPU fallback")
        return "cuda"
    if d == "cpu":
        return "cpu"
    raise ValueError(f"unknown TCN device {cfg_device!r} (use 'cuda' or 'cpu')")


# ---------------------------------------------------------------------------
# Configuration (mirrors configs/train_d2.yaml ``train_d2:``; pinned by tests)
# ---------------------------------------------------------------------------


class TcnV3Config(BaseModel):
    """Whole ``train_d2`` block of configs/train_d2.yaml."""

    # --- sequence builder ---
    window: int = 90                          # W: last W decision days < D
    cat_column: str = "cluster"
    # --- architecture ---
    d_model: int = 128
    blocks: int = 7                            # dilated causal blocks (6-8)
    kernel: int = 3
    dropout: float = 0.15
    # --- training ---
    max_epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    early_stopping_rounds: int = 5
    early_stopping_eval_frac: float = 0.15     # tail of train days (inner)
    # --- hardware / determinism ---
    device: str = "cuda"
    amp_bf16: bool = True
    use_deterministic_algorithms: bool = True
    # --- ensemble ---
    seeds: tuple[int, ...] = (7, 11, 15, 19, 23)   # 5 seeds (averaged)
    # --- multi-task heads ---
    y_pos_weight: float | None = None          # None -> train n_neg/n_pos
    huber_delta: float = 1.0
    barrier_classes: tuple[str, ...] = BARRIER_ORDER
    hazard_bins: int = 8                       # discrete time-to-barrier bins
    use_sample_weights: bool = True            # au*cls_w in the fit loss
    head_weights: dict[str, float] = Field(default_factory=dict)
    # --- F3 feature contract (never features: labels/meta/costs, D1 parity) ---
    feature_meta_excluded: tuple[str, ...] = ()
    include_na_flags: bool = True
    # --- validation / decision (reused E1 machinery) ---
    walk_forward: WfCvV2Config = Field(default_factory=WfCvV2Config)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    threshold: ThresholdV2Config = Field(default_factory=ThresholdV2Config)
    baselines: BaselinesV2Config = Field(default_factory=BaselinesV2Config)


# ---------------------------------------------------------------------------
# Targets (labels of *each* row's own window), built once, pure
# ---------------------------------------------------------------------------


class TcnTargets(NamedTuple):
    """Per-row learning targets, aligned to ``dataset`` rows."""

    y: np.ndarray            # int64 0/1
    r: np.ndarray            # float64 ``r_multiple`` (label outcome, not feature)
    barrier_id: np.ndarray   # int64 0..n_barrier-1 (BARRIER_ORDER)
    dur_bin: np.ndarray      # int64 0..hazard_bins-1 (time to barrier, binned)
    event: np.ndarray        # bool  (True = barrier hit, False = timeout censored)


def barrier_id_map(classes: Sequence[str]) -> dict[str, int]:
    """Sort-order-stable mapping barrier string -> class id."""
    return {str(c): i for i, c in enumerate(classes)}


def time_to_barrier_targets(
    dataset: pd.DataFrame,
    hazard_bins: int,
    classes: Sequence[str] = BARRIER_ORDER,
) -> tuple[np.ndarray, np.ndarray]:
    """Discrete time-to-barrier targets from the frozen labels.

    Trading-day lag ``ttb = ordinal(t1_day) - ordinal(day)`` on the dataset's
    own sorted trading-day calendar (``t1_day`` derived from ``t1_ts``; the
    label outcome -- never a feature). Duration is clipped to ``[1, +inf)`` and
    binned ``dur_bin = min(ttb - 1, hazard_bins - 1)``; ``event = (barrier !=
    'time')`` (timeouts are right-censored). Returns ``(dur_bin, event)``
    aligned to ``dataset`` rows. Pure and deterministic.
    """
    if hazard_bins < 2:
        raise ValueError(f"hazard_bins must be >= 2, got {hazard_bins}")
    if "day" not in dataset.columns:
        raise ValueError("time_to_barrier_targets needs a 'day' column")
    t1 = _t1_day(dataset)
    days = pd.DatetimeIndex(pd.to_datetime(dataset["day"], errors="coerce")
                            ).normalize()
    cal = days.unique().sort_values()
    o_d = np.searchsorted(cal, days.to_numpy())
    o_t = np.searchsorted(cal, t1.to_numpy())
    ttb = np.clip(o_t - o_d, 1, int(2**31 - 1)).astype(np.int64)
    dur_bin = np.minimum(ttb - 1, int(hazard_bins) - 1).astype(np.int64)
    bar = dataset["barrier"].astype(str).to_numpy()
    idmap = barrier_id_map(classes)
    hit = np.array([c not in ("time",) for c in bar], dtype=bool)
    return dur_bin, hit


def _t1_day(dataset: pd.DataFrame) -> pd.DatetimeIndex:
    """Normalized label-end day (UTC-naive) from ``t1_ts`` (added if absent)."""
    if "t1_day" in dataset.columns:
        return pd.DatetimeIndex(pd.to_datetime(dataset["t1_day"], errors="coerce")
                                ).normalize()
    if "t1_ts" not in dataset.columns:
        raise ValueError("dataset needs 't1_ts' (labels join) for WFCV/targets")
    return pd.DatetimeIndex(pd.to_datetime(dataset["t1_ts"], errors="coerce")
                            ).tz_localize(None).normalize()


# ---------------------------------------------------------------------------
# Sequence preprocessor + builder (PIT: strictly prior days, per contract)
# ---------------------------------------------------------------------------


def fit_sequence_preprocessor(
    dataset: pd.DataFrame,
    feature_names: Sequence[str],
    cat_column: str,
    window: int,
) -> dict[str, Any]:
    """Fit the TCN sequence preprocessor on the *train* segment only.

    Per-channel statistics (median / std) are computed on ``segment == 'train'``
    rows (fitted transformation -- no val/test information). The window is a
    hyper-parameter stored in the artifact. ``cat_column`` category ids are
    fitted from the full dataset (a PIT-known family label, like D1). Returns a
    picklable dict consumed by :func:`build_sequences`.
    """
    feats = [str(c) for c in feature_names]
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if cat_column in feats:
        feats = [c for c in feats if c != cat_column]
    tr = dataset[dataset["segment"].astype(str) == "train"]
    med: list[float] = []
    std: list[float] = []
    for c in feats:
        v = pd.to_numeric(tr[c], errors="coerce").to_numpy(dtype=np.float64)
        m = float(np.nanmedian(v)) if len(v) else float("nan")
        s = float(np.nanstd(v)) if len(v) else float("nan")
        med.append(0.0 if not np.isfinite(m) else m)
        std.append(1.0 if not (np.isfinite(s) and s > 1e-9) else s)
    if cat_column in dataset.columns:
        cats = sorted({str(v) for v in dataset[cat_column].astype(str).unique()
                       if not pd.isna(v)})
    else:
        cats = []
    cat_id = {c: i for i, c in enumerate(cats)}
    return {
        "kind": "tcn",
        "feature_names": list(feats),
        "cat_column": str(cat_column),
        "categories": cats,
        "cat_id": cat_id,
        "median": np.asarray(med, dtype=np.float64),
        "std": np.asarray(std, dtype=np.float64),
        "window": int(window),
    }


def _sorted_group_starts(cid_sorted: np.ndarray) -> np.ndarray:
    """Global start index of each contract group in the (contract, day) sort."""
    n = len(cid_sorted)
    starts = np.flatnonzero(np.r_[True, cid_sorted[1:] != cid_sorted[:-1]])
    ends = np.r_[starts[1:], n]
    return np.repeat(starts, ends - starts)


def window_history_indices(n: int, group_start: np.ndarray, w: int) -> np.ndarray:
    """[n, W] global row index of each window position (-1 where no history).

    Position ``k`` of row ``i`` is global row ``i - (W - 1 - k)`` (chronological:
    the oldest history is at position 0, day ``D-1`` at position W-1). Invalid
    positions (fewer than ``w`` prior days of the same contract, i.e. outside
    ``[group_start[i], i)``) are -1. Pure, no I/O.
    """
    idx = np.arange(n, dtype=np.int64)
    base = idx[:, None] + np.arange(-int(w) + 1, 1, dtype=np.int64)[None, :]
    valid = base >= group_start[:, None]
    return np.where(valid, base, -1)


def build_sequences(
    dataset: pd.DataFrame, pp: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic window tensors for every row.

    Returns ``(X, cat_ids)`` aligned to ``dataset`` (reset index) rows:

    - ``X`` float32 ``[n, W, C]``: standardized channels (``(x-med)/std``,
      NaN -> train median == 0 after standardization, early-position padding ->
      0);
    - ``cat_ids`` int64 ``[n]``: fitted category id of ``cat_column`` (unknown
      -> last id).

    Pure (no RNG); PIT by construction -- position ``k`` uses global row
    ``i - (W - 1 - k)`` which is always before row ``i`` of the same contract.
    """
    feats = pp["feature_names"]
    w = int(pp["window"])
    frame = dataset.reset_index(drop=True)
    n = len(frame)
    med = np.asarray(pp["median"], dtype=np.float64)
    std = np.asarray(pp["std"], dtype=np.float64)
    mats: list[np.ndarray] = []
    for c in feats:
        v = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=np.float64)
        v = np.where(np.isfinite(v), v, med[len(mats)])
        mats.append((v - med[len(mats)]) / std[len(mats)])
    feats_mat = np.column_stack(mats).astype(np.float32)   # [n, C]

    day = pd.DatetimeIndex(pd.to_datetime(frame["day"], errors="coerce")
                           ).normalize().to_numpy(dtype="datetime64[ns]")
    cid = frame["contract_id"].astype(str).to_numpy()
    order = np.lexsort((day, cid))                          # stable (contract, day)
    f_sorted = feats_mat[order]
    c_sorted = cid[order]
    group_start = _sorted_group_starts(c_sorted)
    hist = window_history_indices(n, group_start, w)        # [n, W] or -1
    valid = hist >= 0
    hist_safe = np.where(valid, hist, 0)
    X_sorted = np.take(f_sorted, hist_safe, axis=0)         # [n, W, C]
    X_sorted = np.where(valid[:, :, None], X_sorted, np.float32(0.0))

    cat_arr = frame[pp["cat_column"]].astype(str).to_numpy() if \
        pp["cat_column"] in frame.columns else \
        np.full(n, "", dtype=object)
    cat_ids = np.array(
        [pp["cat_id"].get(v, len(pp["categories"]) - 1) for v in cat_arr],
        dtype=np.int64)

    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n, dtype=np.int64)
    return X_sorted[inv].astype(np.float32), cat_ids.astype(np.int64)


def window_day_dates(dataset: pd.DataFrame, window: int) -> np.ndarray:
    """[n, W] ``datetime64[ns]`` decision-day timestamps inside each window.

    Mirrors :func:`build_sequences` ordering for the no-lookahead date asserts
    (NaT = padding where fewer than ``window`` prior contract days exist).
    Pure.
    """
    frame = dataset.reset_index(drop=True)
    n = len(frame)
    day = pd.DatetimeIndex(pd.to_datetime(frame["day"], errors="coerce")
                           ).normalize().to_numpy(dtype="datetime64[ns]")
    cid = frame["contract_id"].astype(str).to_numpy()
    order = np.lexsort((day, cid))
    day_sorted = day[order]
    c_sorted = cid[order]
    group_start = _sorted_group_starts(c_sorted)
    hist = window_history_indices(n, group_start, int(window))
    valid = hist >= 0
    dates_arr = np.full((n, int(window)), np.datetime64("NaT", "ns"),
                        dtype="datetime64[ns]")
    safe = np.where(valid, hist, 0)
    filled = day_sorted[safe]
    dates_arr[valid] = filled[valid]
    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n, dtype=np.int64)
    return dates_arr[inv]


# ---------------------------------------------------------------------------
# Model: dilated causal TCN with multi-task heads
# ---------------------------------------------------------------------------


class _CausalBlock(nn.Module):
    """One dilated causal conv block (kernel 3, left-only padding -> causal)
    with LayerNorm + ReLU + dropout and a residual connection."""

    def __init__(self, d: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=int(kernel),
                             dilation=int(dilation), bias=False)
        self.norm = nn.LayerNorm(d)
        self.act = nn.ReLU(inplace=False)
        self.drop = nn.Dropout(float(dropout))
        self.pad = (int(kernel) - 1) * int(dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d]
        h = x.transpose(1, 2)                  # [B, d, L]
        h = F.pad(h, (self.pad, 0))            # causal left pad
        h = self.conv(h).transpose(1, 2)       # [B, L, d]
        h = self.drop(self.act(self.norm(h)))
        return x + h                           # residual


class TcnV3(nn.Module):
    """Dilated causal TCN over per-row windows ``[B, W, C]``.

    Input projection ``Linear(C -> d_model)`` + per-family cluster embedding
    (added everywhere), ``blocks`` dilated causal residual blocks, then four
    heads on the last hidden state: ``y`` (logit), ``r``, ``barrier`` (logits,
    ``n_barrier``), ``hazard`` (logits, ``hazard_bins``).
    """

    def __init__(
        self,
        n_channels: int,
        n_cats: int,
        d_model: int,
        blocks: int,
        kernel: int,
        dropout: float,
        n_barrier: int,
        n_hazard_bins: int,
    ):
        super().__init__()
        d_model = int(d_model)
        self.input_proj = nn.Linear(int(n_channels), d_model)
        self.cluster_emb = nn.Embedding(max(1, int(n_cats)), d_model)
        self.blocks = nn.ModuleList([
            _CausalBlock(d_model, int(kernel), dilation=2 ** b, dropout=dropout)
            for b in range(int(blocks))
        ])
        self.head_y = nn.Linear(d_model, 1)
        self.head_r = nn.Linear(d_model, 1)
        self.head_barrier = nn.Linear(d_model, int(n_barrier))
        self.head_hazard = nn.Linear(d_model, int(n_hazard_bins))

    def forward(self, x: torch.Tensor, cat: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.input_proj(x)
        if cat is not None:
            h = h + self.cluster_emb(cat)[:, None, :]
        for blk in self.blocks:
            h = blk(h)
        z = h[:, -1, :]
        return {
            "y": self.head_y(z).squeeze(-1),
            "r": self.head_r(z).squeeze(-1),
            "barrier": self.head_barrier(z),
            "hazard": self.head_hazard(z),
        }

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def hazard_nll(
    logits: torch.Tensor, dur_bin: torch.Tensor, event: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Scalar negative log-likelihood of a discrete-time hazard model.

    ``logits`` are per-bin hazards (sigmoid); ``dur_bin`` is the 0-based binned
    duration; ``event`` marks uncensored barrier hits (timeouts are
    right-censored at ``dur_bin``).
    """
    h = torch.sigmoid(logits).clamp(eps, 1.0 - eps)
    K = h.size(1)
    arange = torch.arange(K, device=logits.device).to(h.dtype)
    j = dur_bin.long().clamp(0, K - 1)
    lt = arange[None, :] < j[:, None]
    log1m = torch.log(1.0 - h)
    S_before = log1m.masked_fill(~lt, 0.0).sum(dim=1)
    h_dur = h.gather(1, j[:, None]).squeeze(-1)
    censored = ~event.reshape_as(j)
    loglik = torch.where(
        event.reshape_as(j),
        S_before + torch.log(h_dur),
        S_before + log1m.gather(1, j[:, None]).squeeze(-1),
    )
    return -loglik.mean()


def multitask_loss(
    out: dict[str, torch.Tensor],
    tgts_y: torch.Tensor,
    tgts_r: torch.Tensor,
    tgts_b: torch.Tensor,
    tgts_dur: torch.Tensor,
    tgts_event: torch.Tensor,
    w: torch.Tensor,
    pos_weight: torch.Tensor,
    cfg: TcnV3Config,
) -> dict[str, torch.Tensor]:
    """Weighted multi-task loss; returns component + total scalars (fp32)."""
    hw = {
        "y": float(cfg.head_weights.get("y", 1.0)),
        "r": float(cfg.head_weights.get("r", 1.0)),
        "barrier": float(cfg.head_weights.get("barrier", 1.0)),
        "hazard": float(cfg.head_weights.get("hazard", 1.0)),
    }
    y = tgts_y.float()
    l_y = F.binary_cross_entropy_with_logits(
        out["y"].float(), y, pos_weight=pos_weight, reduction="none")
    r_fin = torch.isfinite(tgts_r)
    r_imp = torch.where(r_fin, tgts_r.float(), torch.zeros_like(tgts_r.float()))
    l_r = F.smooth_l1_loss(out["r"].float(), r_imp, beta=float(cfg.huber_delta),
                           reduction="none")
    l_r = torch.where(r_fin, l_r, torch.zeros_like(l_r))
    l_b = F.cross_entropy(out["barrier"].float(), tgts_b.long(), reduction="none")
    l_h = _hazard_row(
        out["hazard"].float(), tgts_dur, tgts_event)
    total = (hw["y"] * l_y + hw["r"] * l_r + hw["barrier"] * l_b
             + hw["hazard"] * l_h)
    return {
        "total": (w * total).mean(),
        "y": (w * l_y).mean(),
        "r": (w * l_r).mean() if bool(r_fin.any()) else torch.zeros((), dtype=l_r.dtype),
        "barrier": (w * l_b).mean(),
        "hazard": (w * l_h).mean(),
    }


def _hazard_row(
    logits: torch.Tensor, dur_bin: torch.Tensor, event: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-row hazard NLL (used inside :func:`multitask_loss`)."""
    h = torch.sigmoid(logits).clamp(eps, 1.0 - eps)
    K = h.size(1)
    arange = torch.arange(K, device=logits.device).to(h.dtype)
    j = dur_bin.long().clamp(0, K - 1)
    lt = arange[None, :] < j[:, None]
    log1m = torch.log(1.0 - h)
    S_before = log1m.masked_fill(~lt, 0.0).sum(dim=1)
    h_dur = h.gather(1, j[:, None]).squeeze(-1)
    ldur = log1m.gather(1, j[:, None]).squeeze(-1)
    return torch.where(
        event.reshape_as(j),
        S_before + torch.log(h_dur),
        S_before + ldur,
    )


# ---------------------------------------------------------------------------
# Training / inference helpers
# ---------------------------------------------------------------------------


@contextmanager
def deterministic_torch(seed: int, enable: bool = True) -> Iterator[None]:
    """Set seed + deterministic algorithms (and a single thread on CPU) for a
    reproducible fit; restores the previous global torch state on exit."""
    if not enable:
        torch.manual_seed(int(seed))
        yield
        return
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_threads = torch.get_num_threads()
    prev_bench = torch.backends.cudnn.benchmark
    prev_seed = torch.initial_seed()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        # Single thread is required for byte-identical CPU results (and harmless
        # on CUDA, where the work is the conv kernels).
        torch.set_num_threads(1)
        yield
    finally:
        try:
            torch.use_deterministic_algorithms(prev_det)
        except Exception:
            pass
        torch.backends.cudnn.benchmark = prev_bench
        torch.set_num_threads(prev_threads)
        torch.manual_seed(prev_seed)


def _amp_ctx(device: str, enable: bool) -> Any:
    if device.startswith("cuda") and enable:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _state_sha(model: nn.Module) -> str:
    buf = bytearray()
    for k in sorted(model.state_dict()):
        buf += k.encode() + model.state_dict()[k].detach().to("cpu",
                                                               dtype=torch.float32
                                                               ).numpy().tobytes()
    return hashlib.sha256(bytes(buf)).hexdigest()


def _fixed_batches(idx: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Deterministic (non-shuffled) contiguous batch partition of ``idx``."""
    if len(idx) == 0:
        return []
    n = len(idx)
    return [idx[s:s + batch_size] for s in range(0, n, batch_size)]


def fit_tcn_model(
    dataset: pd.DataFrame,
    pp: dict[str, Any],
    X: np.ndarray,
    cat_ids: np.ndarray,
    tgts: TcnTargets,
    cfg: TcnV3Config,
    seed: int,
    device: str,
    row_mask: np.ndarray,
    weights: np.ndarray,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fit one TCN on ``row_mask`` rows (train only) with inner early stopping
    on the last ``early_stopping_eval_frac`` train *days* (never val/test).

    Deterministic: seed + ``torch.use_deterministic_algorithms(True)`` + fixed
    batch order + single thread; the fitted ``state_dict`` SHA256 is recorded so
    a repeat fit can be proven byte-identical.
    """
    row_mask = np.asarray(row_mask, dtype=bool)
    if len(row_mask) != len(dataset):
        raise ValueError("row_mask must align with dataset rows")
    n = len(dataset)
    days = pd.DatetimeIndex(pd.to_datetime(dataset["day"], errors="coerce")
                            ).normalize().to_numpy(dtype="datetime64[ns]")
    fit_all = np.flatnonzero(row_mask)
    tr_days = np.unique(days[fit_all])
    n_eval_days = max(1, int(round(len(tr_days) * float(cfg.early_stopping_eval_frac))))
    cut = tr_days[-n_eval_days]
    es_on = n_eval_days > 0 and len(fit_all) > len(tr_days)
    if es_on:
        fit_idx = fit_all[days[fit_all] < cut]
        eval_idx = fit_all[days[fit_all] >= cut]
    else:
        fit_idx = fit_all
        eval_idx = np.empty(0, dtype=np.int64)
    if len(fit_idx) == 0:
        raise ValueError("TCN fit subset is empty (no train rows left)")
    if not np.isfinite(weights[fit_idx]).all():
        raise ValueError("TCN sample weights must be finite on the fit subset")

    y_arr = np.array(tgts.y, dtype=np.int64)   # fresh writable array -> no shared-memory warning
    n_pos = int((y_arr[fit_idx] == 1).sum())
    n_neg = int(fit_idx.sum()) - n_pos
    if n_pos == 0:
        raise ValueError("TCN fit subset has no positives for the y head")
    pos_w = (cfg.y_pos_weight if cfg.y_pos_weight is not None
             else n_neg / max(1, n_pos))

    n_channels = int(X.shape[2])
    n_cats = max(1, int(len(pp["categories"])))

    x_all = torch.from_numpy(np.ascontiguousarray(X)).to(device)
    c_all = torch.from_numpy(np.ascontiguousarray(cat_ids)).to(device)
    t_y = torch.from_numpy(np.ascontiguousarray(y_arr)).to(device)
    t_r = torch.from_numpy(np.ascontiguousarray(tgts.r.astype(np.float64))).to(device)
    t_b = torch.from_numpy(np.ascontiguousarray(tgts.barrier_id)).to(device)
    t_dur = torch.from_numpy(np.ascontiguousarray(tgts.dur_bin)).to(device)
    t_ev = torch.from_numpy(np.ascontiguousarray(tgts.event)).to(device)
    w_all = torch.from_numpy(np.ascontiguousarray(weights.astype(np.float64))).to(device)
    # NOTE(P6-FIX): fit rows' GLOBAL indices (chunk slices of `fit_idx`) can exceed
    # len(fit_idx) on real data (train rows scattered across contracts), so `w_fit`
    # must stay full-length to be indexed by global indices. Normalizing by the
    # fit-subset mean keeps the same relative scale as before (identical values for
    # every row, so smoke/determinism are preserved) and fixes the CUDA
    # device-side assert (out-of-bounds index) that fired on the real F3 run.
    w_scale = w_all[fit_idx].mean().clamp_min(1e-12)
    w_fit = w_all / w_scale
    pw = torch.tensor(float(pos_w), device=device)

    batches = _fixed_batches(fit_idx, int(cfg.batch_size))
    eval_rows = torch.from_numpy(eval_idx).to(device)

    best_state: dict[str, Any] | None = None
    best_eval: float | None = None
    best_epoch: int = -1
    patience = int(cfg.early_stopping_rounds)
    bad = 0
    eval_history: list[float] = []
    train_history: list[float] = []
    entered = deterministic_torch(seed, bool(cfg.use_deterministic_algorithms))
    with entered:
        # Model init consumes the global RNG -> construct INSIDE the seeded
        # context so two identical fits start from the same RNG position and
        # are byte-identical (D2 determinism contract).
        model = TcnV3(n_channels, n_cats, cfg.d_model, cfg.blocks, cfg.kernel,
                      cfg.dropout, len(cfg.barrier_classes), cfg.hazard_bins)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr),
                                weight_decay=float(cfg.weight_decay))
        for epoch in range(int(cfg.max_epochs)):
            model.train()
            epoch_loss = 0.0
            for chunk in batches:
                opt.zero_grad(set_to_none=True)
                xb = x_all[chunk]
                cb = c_all[chunk]
                with _amp_ctx(device, bool(cfg.amp_bf16)):
                    out = model(xb, cb)
                loss = multitask_loss(
                    out, t_y[chunk], t_r[chunk], t_b[chunk], t_dur[chunk],
                    t_ev[chunk], w_fit[chunk], pw, cfg)["total"]
                loss.backward()
                opt.step()
                epoch_loss += float(loss.item())
            train_history.append(epoch_loss / max(1, len(batches)))
            if len(eval_rows) > 0:
                model.eval()
                with torch.no_grad():
                    xe, ce = x_all[eval_rows], c_all[eval_rows]
                    with _amp_ctx(device, bool(cfg.amp_bf16)):
                        oev = model(xe, ce)
                    ev = multitask_loss(
                        oev, t_y[eval_rows], t_r[eval_rows], t_b[eval_rows],
                        t_dur[eval_rows], t_ev[eval_rows],
                        torch.ones(len(eval_rows), device=device), pw, cfg)["total"]
                    ev_val = float(ev.item())
                eval_history.append(ev_val)
                if best_eval is None or ev_val < best_eval - 1e-12:
                    best_eval = ev_val
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience and best_state is not None:
                        break
            else:
                eval_history.append(float("nan"))
                if (epoch + 1) >= int(cfg.max_epochs):
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    info: dict[str, Any] = {
        "seed": int(seed),
        "device": str(device),
        "amp_bf16": bool(cfg.amp_bf16),
        "params": model.param_count(),
        "n_fit_rows": int(len(fit_idx)),
        "n_eval_rows": int(len(eval_idx)),
        "n_epochs_ran": int(len(train_history)),
        "best_epoch": int(best_epoch),
        "best_eval_loss": best_eval,
        "eval_tail_days": int(n_eval_days),
        "eval_cut_day": str(pd.Timestamp(cut).date()),
        "pos_weight": float(pos_w),
        "early_stopping": bool(es_on and best_state is not None),
        "state_dict_sha256": _state_sha(model),
        "train_loss_first": float(train_history[0]) if train_history else None,
        "train_loss_last": float(train_history[-1]) if train_history else None,
        "eval_loss_history_len": len(eval_history),
    }
    # amp reachable record
    info["amp_bf16"] = bool(cfg.amp_bf16 and device.startswith("cuda"))
    return model, info


def predict_tcn(
    model: nn.Module,
    X: np.ndarray,
    cat_ids: np.ndarray,
    cfg: TcnV3Config,
    device: str,
    batch_size: int | None = None,
) -> np.ndarray:
    """``P(y=1) = sigmoid(y_head)`` per row (eval mode, no gradient)."""
    bs = int(batch_size or max(1, cfg.batch_size))
    model.eval()
    out = np.empty(len(X), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(X), bs):
            e = min(s + bs, len(X))
            xb = torch.from_numpy(np.ascontiguousarray(X[s:e])).to(device)
            cb = torch.from_numpy(np.ascontiguousarray(cat_ids[s:e])).to(device)
            with _amp_ctx(device, bool(cfg.amp_bf16 and device.startswith("cuda"))):
                o = model(xb, cb)
            out[s:e] = torch.sigmoid(o["y"].float()).detach().cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# Purged WFCV (OOF) for one seed
# ---------------------------------------------------------------------------


def _train_weights(dataset: pd.DataFrame, use: bool) -> np.ndarray:
    """``au*cls_w`` on train rows when requested, else an all-ones array."""
    if not use:
        return np.ones(len(dataset), dtype=np.float64)
    return sample_weight_v2(dataset, dataset["segment"].astype(str) == "train")


def wfcv_tcn(
    dataset: pd.DataFrame,
    pp: dict[str, Any],
    X: np.ndarray,
    cat_ids: np.ndarray,
    tgts: TcnTargets,
    cfg: TcnV3Config,
    seed: int,
    device: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """OOF ``P(y=1)`` per train row (NaN on skipped folds) + fold results.

    Uses the same purged expanding walk-forward geometry as D1
    (``wf_cv_folds_v2``); each used fold fits a TCN on the purged fold-train and
    scores its embargoed eval block. Sequences are built once (windows are PIT
    by construction) and subset by the fold masks.
    """
    seg = dataset["segment"].astype(str).to_numpy()
    tr_rows = np.flatnonzero(seg == "train")
    oof = np.full(len(tr_rows), np.nan, dtype=np.float64)
    pos_map = {int(v): i for i, v in enumerate(tr_rows)}
    weights = _train_weights(dataset, bool(cfg.use_sample_weights))
    folds: list[dict[str, Any]] = []
    for train_mask, eval_mask, finfo in wf_cv_folds_v2(dataset, cfg.walk_forward):
        if not finfo["used"]:
            folds.append({**finfo, "aucpr": None})
            continue
        tr_idx = np.flatnonzero(train_mask)
        ev_idx = np.flatnonzero(eval_mask)
        if len(tr_idx) == 0 or len(ev_idx) == 0:
            folds.append({**finfo, "aucpr": None, "reason": "empty_fold"})
            continue
        _m, _i = fit_tcn_model(dataset, pp, X, cat_ids, tgts, cfg, seed,
                                device, train_mask, weights)
        p = predict_tcn(_m, X[ev_idx], cat_ids[ev_idx], cfg, device)
        y_ev = np.asarray(tgts.y[ev_idx], dtype=np.int64)
        folds.append({
            **finfo,
            "n_pos_eval": int((y_ev == 1).sum()),
            "aucpr": pr_auc(y_ev, p) if int((y_ev == 1).sum()) else None,
        })
        for g, pr in zip(ev_idx, p):
            if int(g) in pos_map:
                oof[pos_map[int(g)]] = pr
    return oof, folds


# ---------------------------------------------------------------------------
# Ensemble stats (mean / uncertainty)
# ---------------------------------------------------------------------------


def ensemble_stats(probs: Sequence[np.ndarray]) -> dict[str, Any]:
    """Mean/std of ``P(y=1)`` across seeds, aligned per row.

    ``mean`` and ``std`` follow the caller's row order; ``std`` is the
    cross-seed standard deviation (``ddof=0``, 0 for a single seed) used as the
    ``p_std`` uncertainty signal in the predictions.
    """
    arr = np.column_stack([np.asarray(p, dtype=np.float64) for p in probs])
    if arr.shape[1] == 0:
        raise ValueError("ensemble_stats needs at least one seed")
    if arr.shape[1] == 1:
        std = np.zeros(arr.shape[0], dtype=np.float64)
    else:
        std = np.std(arr, axis=1, ddof=0)
    return {"mean": np.mean(arr, axis=1), "std": std,
            "n_seeds": int(arr.shape[1])}


# ---------------------------------------------------------------------------
# Within-day ranking utility (judge parity; pure)
# ---------------------------------------------------------------------------


def within_day_pr_auc(predictions: pd.DataFrame) -> float:
    """Mean PR-AUC of ``p_calibrated`` inside each decision day (the judge's
    ``rank within day`` axis, eval_harness). NaN when no day has both >= 1
    positive and >= 2 rows."""
    out = predictions.copy()
    out["day"] = pd.to_datetime(out["day"], errors="coerce").dt.normalize()
    vals: list[float] = []
    for _, grp in out.groupby("day", sort=True):
        if int(len(grp)) < 2:
            continue
        yy = pd.to_numeric(grp["y"], errors="coerce").to_numpy(dtype=np.int64)
        if int((yy == 1).sum()) < 1:
            continue
        pp = pd.to_numeric(grp["p_calibrated"], errors="coerce").to_numpy(dtype=float)
        if np.any(~np.isfinite(pp)):
            continue
        vals.append(pr_auc(yy, pp))
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------------------
# Top-level trainer (train+val; test = single power-check, never selection)
# ---------------------------------------------------------------------------


@dataclass
class FitResultTcnV3:
    """Everything a D2 training run produced, serialisable."""

    seeds: list[int]
    model_ensemble: list[Any]                 # per-seed final TCN modules
    preprocessor: dict[str, Any]
    calibrator: Any
    calibration: dict[str, Any]
    threshold_result: ThresholdResultV2
    feature_names: list[str]
    segment_metrics: dict[str, dict[str, Any]]
    val_metrics: dict[str, Any]
    val_baselines: dict[str, Any]
    test_power: dict[str, Any]
    oof: dict[str, Any]
    wf_aucpr_mean: float
    wf_aucpr_std: float
    wf_n_used_folds: int
    wf_fold_results: list[dict[str, Any]]
    per_seed_fit_info: list[dict[str, Any]]
    wf_aucpr_per_seed: list[float]
    ensemble_uncertainty: dict[str, Any]
    weights: dict[str, Any]
    cost_stats: dict[str, Any]
    conditional_returns: dict[str, Any]
    params_total: int
    run_time_sec: float
    config: dict[str, Any]
    #: T0 contract + ``p_std`` over every (joined, non-excluded) dataset row.
    predictions: pd.DataFrame | None = None


def train_tcn_v3(
    dataset: pd.DataFrame,
    cfg: TcnV3Config,
    *,
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    cost_model: Any,
    feature_columns: Sequence[str] | None = None,
    go_ratios: dict[str, float] | None = None,
) -> FitResultTcnV3:
    """Train + calibrate + threshold the 5-seed TCN ensemble (never test).

    ``dataset`` must carry the F3 served schema (labels joined: ``t1_ts``,
    ``entry``/``sl``, ``r_multiple``, ``barrier``, ``au``/``cls_w``); rows with
    ``segment == 'excluded'`` are ignored. Test rows are scored once for the
    power-check only and never influence fitting, calibration, weights,
    thresholds or the ensemble.
    """
    import time

    t0 = time.perf_counter()
    dataset = dataset[dataset["segment"].astype(str).isin(
        ["train", "val", "test"])].reset_index(drop=True)
    if "t1_day" not in dataset.columns:
        dataset["t1_day"] = _t1_day(dataset)

    feats = feature_columns_v3(dataset, extra=feature_columns or (),
                               categorical=(cfg.cat_column,),
                               meta_excluded=cfg.feature_meta_excluded,
                               include_na_flags=cfg.include_na_flags)
    leak = [c for c in META_EXCLUDED_V2 if c in feats]
    if leak:
        raise ValueError(f"M4: TCN feature input leaks label/meta columns: {leak}")
    leak_x = [c for c in TCN_EXTRA_EXCLUDED if c in feats]
    if leak_x:
        raise ValueError(
            f"M4: TCN feature input leaks frozen-label config columns: {leak_x}")
    dataset, cost_stats = attach_costs_v2(dataset, sec2asset, families,
                                          cost_model, go_ratios=go_ratios)
    num_feats = [c for c in feats if c != cfg.cat_column]
    pp = fit_sequence_preprocessor(dataset, num_feats, cfg.cat_column,
                                   cfg.window)
    X, cat_ids = build_sequences(dataset, pp)
    tgts = _build_targets(dataset, cfg)
    seg = dataset["segment"].astype(str).to_numpy()
    tr_mask = seg == "train"
    va_mask = seg == "val"
    te_mask = seg == "test"
    if not tr_mask.any() or not va_mask.any():
        raise ValueError("train_tcn_v3 needs non-empty train and val segments")
    device = resolve_device(cfg.device)
    weights = _train_weights(dataset, bool(cfg.use_sample_weights))

    # --- per-seed OOF (WFCV) + final full-train models -----------------------
    per_seed_fit: list[Any] = []
    per_seed_info: list[dict[str, Any]] = []
    per_seed_probs: list[np.ndarray] = []
    per_seed_oof: list[np.ndarray] = []
    per_seed_wf: list[float] = []
    all_folds: list[dict[str, Any]] = []
    for seed in [int(s) for s in cfg.seeds]:
        oof_s, folds_s = wfcv_tcn(dataset, pp, X, cat_ids, tgts, cfg, seed, device)
        model_s, info_s = fit_tcn_model(dataset, pp, X, cat_ids, tgts, cfg, seed,
                                        device, tr_mask, weights)
        p_s = predict_tcn(model_s, X, cat_ids, cfg, device)
        per_seed_fit.append(model_s)
        per_seed_info.append(info_s)
        per_seed_probs.append(p_s)
        per_seed_oof.append(oof_s)
        used = [f for f in folds_s if f.get("used") and f.get("aucpr") is not None]
        arr = np.asarray([f["aucpr"] for f in used], dtype=float)
        per_seed_wf.append(float(arr.mean()) if len(arr) else float("nan"))
        all_folds.extend(folds_s)
        if cfg.walk_forward.require_used_folds and \
                int(sum(1 for f in folds_s if f.get("used"))) < \
                int(cfg.walk_forward.require_used_folds):
            raise ValueError(
                f"TCN WFCV used_folds < {cfg.walk_forward.require_used_folds} "
                f"(seed {seed})")

    ens = ensemble_stats(per_seed_probs)
    p_raw = ens["mean"]
    p_std = ens["std"]
    # OOF = mean of per-seed WFCV OOF (train rows only)
    oof_rows = np.flatnonzero(tr_mask)
    oof_arr = np.column_stack(per_seed_oof)  # [n_train, n_seeds]
    # mean across seeds over rows with >= 1 finite seed; all-NaN rows -> NaN
    # (covered only by rows touched by a used fold); avoid the nanmean
    # "Mean of empty slice" RuntimeWarning.
    valid_oof = np.isfinite(oof_arr)
    counts = np.count_nonzero(valid_oof, axis=1)
    sums = np.where(valid_oof, oof_arr, 0.0).sum(axis=1)
    oof = np.divide(sums, counts, out=np.full(len(counts), np.nan),
                    where=counts > 0)
    finite = np.isfinite(oof)
    if int(finite.sum()) < 2:
        raise ValueError("too few finite TCN OOF predictions to calibrate")

    cal, cal_info = fit_calibration(oof[finite], tgts.y[oof_rows][finite],
                                    cfg.calibration)
    cal_info["oof_coverage"] = float(finite.mean())
    cal_info["n_oof"] = int(finite.sum())
    cal_info["ensemble"] = {"n_seeds": len(cfg.seeds),
                            "mean_params": float(np.mean(
                                [i["params"] for i in per_seed_info])),
                            "params_total": int(per_seed_info[0]["params"]) if
                            per_seed_info else 0}

    p_cal = np.asarray(cal.predict(np.clip(p_raw, 1e-12, 1.0 - 1e-12)), dtype=float)
    segment_metrics = segment_calibration(dataset, p_cal)

    # --- threshold on calibrated val (cost filter after ranking, MED-2) ------
    val_cal = p_cal[va_mask]
    val_y = np.asarray(tgts.y[va_mask], dtype=np.int64)
    val_c_r = pd.to_numeric(dataset[va_mask]["c_R"], errors="coerce").to_numpy(dtype=float)
    val_cost_ok = dataset[va_mask]["cost_ok"].to_numpy(dtype=bool)
    use_cr = tr_mask | va_mask
    cr_stats = conditional_returns(
        pd.to_numeric(dataset.loc[use_cr, "r_multiple"], errors="coerce").to_numpy(
            dtype=float),
        np.asarray(tgts.y[use_cr], dtype=np.int64))

    thr = select_threshold_v2(
        val_cal, val_y, cfg.threshold,
        val_days=dataset.loc[va_mask, "day"].to_numpy(),
        val_contracts=dataset.loc[va_mask, "contract_id"].to_numpy(),
        c_r_all=val_c_r, cost_ok_all=val_cost_ok,
        e1=cr_stats["E_r_given_y1"], e0=cr_stats["E_r_given_y0"])

    from nn_robot.backtest.metrics import wilson_lower_bound
    final_hits = int(thr.n_hits)
    final_n = int(thr.n_final)
    val_metrics: dict[str, Any] = {
        "threshold": thr.threshold, "status": thr.status,
        "n_cost_ok_base": thr.n_cost_ok_base,
        "cost_ok_base_share": thr.cost_ok_base_share,
        "n_selected_all": thr.n_selected, "n_final": final_n, "n_hits": final_hits,
        "precision": thr.precision, "recall": thr.recall,
        "final_trades_per_month": thr.final_trades_per_month,
        "selectivity": thr.selectivity,
        "n_candidates_per_month_est": thr.n_candidates_per_month_est,
        "c_r_median_final": thr.c_r_median_final,
        "cost_ok_after_threshold": thr.cost_ok_after_threshold,
        "ev": thr.ev, "p_min": thr.p_min, "ev_positive": thr.ev_positive,
        "wilson_lb_95": (wilson_lower_bound(final_hits, final_n) if final_n else None),
    }
    val_baselines = _baselines(val_y, thr, cr_stats, cfg, val_cal, val_cost_ok,
                               val_c_r)

    # --- test power-check (single run, not for selection) ---------------------
    test_power: dict[str, Any] = {}
    if te_mask.any():
        te_cost_ok = dataset[te_mask]["cost_ok"].to_numpy(dtype=bool)
        te_c_r = pd.to_numeric(dataset[te_mask]["c_R"], errors="coerce").to_numpy(dtype=float)
        if thr.threshold is not None:
            p_test = p_cal[te_mask]
            sel = (p_test >= thr.threshold) & te_cost_ok
            n_tt = int(sel.sum())
            n_th = int((np.asarray(tgts.y[te_mask], dtype=np.int64)[sel] == 1).sum())
            te_days = pd.DatetimeIndex(pd.to_datetime(
                dataset[te_mask]["day"])).normalize().to_numpy()
            months = max(1.0, float(len(np.unique(te_days))) / 30.44)
            test_power = {
                "n_candidates": int(te_mask.sum()),
                "n_cost_ok_base": int(te_cost_ok.sum()),
                "n_selected": n_tt, "n_hits": n_th,
                "precision": float(n_th / n_tt) if n_tt else 0.0,
                "wilson_lb_95": (wilson_lower_bound(n_th, n_tt) if n_tt else None),
                "final_trades_per_month": float(n_tt / months),
                "c_r_median_final": float(np.median(te_c_r[sel])) if n_tt else None,
            }
        else:
            test_power = {"reason": "no_threshold",
                          "n_cost_ok_base": int(te_cost_ok.sum())}

    # --- WFCV summary (across seeds) -----------------------------------------
    used = [f for f in all_folds if f.get("used")]
    aucprs = [f["aucpr"] for f in used if f.get("aucpr") is not None]
    arr = np.asarray(aucprs, dtype=float)
    wf_mean = float(arr.mean()) if len(arr) else float("nan")
    wf_std = float(arr.std(ddof=0)) if len(arr) > 1 else float("nan")

    pred_frame = prediction_frame(dataset, p_raw, p_cal)
    pred_frame["p_std"] = p_std
    pred_frame = pred_frame[PREDICTIONS_SCHEMA_TCN]

    ensemble_uncertainty = {
        "mean_p_std": float(np.nanmean(p_std)),
        "pct90_p_std": float(np.nanquantile(p_std, 0.90)),
        "max_p_std": float(np.nanmax(p_std)),
        "n_seeds": int(len(cfg.seeds)),
    }
    run_time = time.perf_counter() - t0
    return FitResultTcnV3(
        seeds=[int(s) for s in cfg.seeds],
        model_ensemble=per_seed_fit,
        preprocessor=pp,
        calibrator=cal,
        calibration=cal_info,
        threshold_result=thr,
        feature_names=list(feats),
        segment_metrics=segment_metrics,
        val_metrics=val_metrics,
        val_baselines=val_baselines,
        test_power=test_power,
        oof={"coverage": float(finite.mean()), "n_oof": int(finite.sum())},
        wf_aucpr_mean=wf_mean, wf_aucpr_std=wf_std,
        wf_n_used_folds=sum(1 for f in all_folds if f.get("used")) // max(1, len(cfg.seeds)) if len(cfg.seeds) else 0,
        wf_fold_results=all_folds,
        per_seed_fit_info=per_seed_info,
        wf_aucpr_per_seed=per_seed_wf,
        ensemble_uncertainty=ensemble_uncertainty,
        weights={"use_sample_weights": bool(cfg.use_sample_weights),
                 "win": "au*cls_w" if cfg.use_sample_weights else "ones"},
        cost_stats=cost_stats,
        conditional_returns=cr_stats,
        params_total=int(per_seed_info[0]["params"]) if per_seed_info else 0,
        run_time_sec=run_time,
        config=cfg.model_dump(),
        predictions=pred_frame,
    )


def _build_targets(dataset: pd.DataFrame, cfg: TcnV3Config) -> TcnTargets:
    dur_bin, event = time_to_barrier_targets(dataset, cfg.hazard_bins,
                                             cfg.barrier_classes)
    idmap = barrier_id_map(cfg.barrier_classes)
    bar = dataset["barrier"].astype(str).to_numpy()
    bad = [b for b in bar if b not in idmap]
    if bad:
        raise ValueError(f"unknown barrier classes {sorted(set(bad))}")
    barrier_id = np.array([idmap[b] for b in bar], dtype=np.int64)
    y = pd.to_numeric(dataset["y"], errors="coerce").to_numpy(dtype=np.int64)
    r = pd.to_numeric(dataset["r_multiple"], errors="coerce").to_numpy(dtype=np.float64)
    return TcnTargets(y=y, r=r, barrier_id=barrier_id, dur_bin=dur_bin,
                      event=event)


def _baselines(
    val_y: np.ndarray, thr: ThresholdResultV2, cr_stats: dict[str, Any],
    cfg: TcnV3Config, val_cal: np.ndarray, val_cost_ok: np.ndarray,
    val_c_r: np.ndarray,
) -> dict[str, Any]:
    bl: dict[str, Any] = {}
    c_base = thr.c_r_median_final if thr.c_r_median_final is not None else \
        float(np.nanmedian(val_c_r[val_cost_ok])) if val_cost_ok.any() else \
        float(np.nanmedian(val_c_r))
    if cfg.baselines.always_long:
        al = always_long_metrics(val_y)
        bl["always_long"] = {**al, "c_r_median_final": c_base,
                             "ev": ev_score(al["precision"],
                                            cr_stats["E_r_given_y1"],
                                            cr_stats["E_r_given_y0"], c_base)}
    if cfg.baselines.random_seeds:
        series = random_precision_series(val_y, cfg.baselines.random_seeds,
                                         int(thr.n_final))
        for r in series:
            r["ev"] = ev_score(r["precision"], cr_stats["E_r_given_y1"],
                               cr_stats["E_r_given_y0"], c_base)
        precs = [r["precision"] for r in series]
        bl["random"] = {"n_selected": int(thr.n_final), "seeds": series,
                        "mean_precision": float(np.mean(precs)) if precs else 0.0,
                        "std_precision": float(np.std(precs)) if len(precs) > 1 else 0.0,
                        "c_r_median_final": c_base}
    return bl


# ---------------------------------------------------------------------------
# GPU diagnostics for the CLI log (pure reads, optional pynvml)
# ---------------------------------------------------------------------------


def gpu_info() -> dict[str, Any]:
    """Current GPU facts for ``run.json`` (name/VRAM/bf16/alloc/peak/util)."""
    if not torch.cuda.is_available():
        return {"available": False}
    props = torch.cuda.get_device_properties(0)
    try:
        import pynvml  # type: ignore
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = int(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        pynvml.nvmlShutdown()
    except Exception:
        util = None
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "vram_total_bytes": int(props.total_memory),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "allocated_bytes": int(torch.cuda.memory_allocated(0)),
        "peak_bytes": int(torch.cuda.max_memory_allocated(0)),
        "util_percent": util,
    }


# ---------------------------------------------------------------------------
# Synthetic F3-shape fixture for TCN (tests / CPU smoke ONLY)
# ---------------------------------------------------------------------------


def synthetic_tcn_frame(
    *,
    seed: int = 3,
    n_train_days: int = 120,
    n_val_days: int = 30,
    n_test_days: int = 30,
    n_families: int = 4,
    pos_rate: float = 0.22,
) -> pd.DataFrame:
    """Deterministic synthetic F3-shape frame with **real** ``barrier`` classes
    (tp/sl/time) consistent with ``y``/``is_timeout`` (the D1 fixture leaves
    ``barrier`` numeric, which a TCN cannot consume).

    ``carry_rank`` stays informative (P(y=1) increases with it) so the model has
    a real within-day signal to learn; the remaining features are noise. Never
    used in production training (RULES 7 / 9).
    """
    df = synthetic_f3_frame(seed=seed, n_train_days=n_train_days,
                            n_val_days=n_val_days, n_test_days=n_test_days,
                            n_families=n_families, pos_rate=pos_rate).copy()
    y = df["y"].astype(int).to_numpy()
    is_timeout = df["is_timeout"].astype(bool).to_numpy()
    rng = np.random.default_rng(seed + 101)
    zero = y == 0
    sl_sel = zero & (rng.random(len(df)) < 0.4)
    is_timeout = np.where(sl_sel, False, zero)
    bar = np.full(len(df), "time", dtype=object)
    bar[y == 1] = "tp"
    bar[sl_sel] = "sl"
    df["barrier"] = bar
    df["is_timeout"] = is_timeout
    return df


__all__ = [
    # config / constants
    "TcnV3Config", "BARRIER_ORDER", "PREDICTIONS_SCHEMA_TCN", "TCN_EXTRA_EXCLUDED",
    "cuda_available_torch", "resolve_device",
    # sequence builder (PIT)
    "fit_sequence_preprocessor", "build_sequences", "window_day_dates",
    "window_history_indices",
    # targets
    "TcnTargets", "time_to_barrier_targets", "barrier_id_map",
    # model / losses
    "TcnV3", "_CausalBlock", "multitask_loss", "hazard_nll",
    "deterministic_torch", "fit_tcn_model", "predict_tcn",
    # CV / ensemble
    "wfcv_tcn", "ensemble_stats", "within_day_pr_auc",
    # top-level
    "FitResultTcnV3", "train_tcn_v3", "gpu_info",
    # test/smoke fixture
    "synthetic_tcn_frame",
    # re-export
    "PREDICTIONS_SCHEMA_V2",
]
