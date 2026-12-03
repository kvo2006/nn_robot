"""D3 -- cross-asset attention over the F3 day-D family panel (PLAN-20261202
section 5 D3 / section 7 P7).

Spec (P7, must):

- *Input*: for every decision row ``(contract_id, day D)`` the **sparse panel**
  of the last ``window`` decision days ``<= D`` (day offset ``W-1`` == ``D``),
  each day holding the tokens of the 16 F3 families (each family == the front
  contract active that day; at most one row per ``(family, day)``, verified on
  F3). Token channels are the exact D1 feature set of the F3 store (resolved
  from the F3 manifest, never hardcoded) minus the identity/target/split/weight
  columns, the cost columns and ``days_to_expiry`` (``feature_meta_excluded`` in
  ``configs/train_d3.yaml`` -- ``days_to_expiry`` is served as an *embedding*
  input, not a raw channel, per the D3 spec). A family with no front contract on
  a day is **absent** (masked out): this is the sparse-panel absence mask.
- *Architecture*: causal-masked self-attention over the flat position sequence
  ``[window * n_families]`` (day-major, then family-major). Each day attends to
  days ``<=`` itself over time (causal mask -- PIT by construction: every token
  uses only ``<= D`` rows whose own features are ``<= D-1``), with full
  cross-sectional attention inside a day. Position tokens carry learned
  embeddings: family, cluster, days-to-expiry (quantile-binned on train),
  day-offset (positional). ``d_model 128``, ``n_heads 4``, ``layers 3``,
  ``dim_feedforward 512``, dropout 0.15; bf16 AMP on GPU (fp32 on CPU).
  Output -- one vector per family: the hidden state of the query token (the
  row's own family at day ``D``) feeds the four heads.
- *Multi-task heads* (identical to D2): ``y`` (BCE with ``pos_weight`` from
  train), ``r_multiple`` (Huber), ``barrier`` (CE-3: tp/sl/time),
  ``time_to_barrier`` (discrete-time hazard on ``hazard_bins``).
- *Seeds*: ``cfg.seeds`` (default 5); ensemble = mean probability over seeds,
  ``p_std`` = std across seeds written as an extra column in the predictions.
- *Validation*: purged expanding WFCV over train days (reuses
  ``wf_cv_folds_v2``: purge = H = 7, embargo = 5, ``>= require_used_folds`` used
  folds asserted per seed); fits are train-only; threshold/calibration on val
  (isotonic **or** Platt -- ``cfg.calibration.method``); test is a single
  power-check only, never selection. Output follows the T0 contract
  (``PREDICTIONS_SCHEMA_V2`` + ``p_std``) plus the SHA256.
- *Degenerate-calibration observability* (D2 finding): the number of *unique*
  calibrated probabilities on val is reported (``n_unique_p_calibrated_val``);
  the D3 default calibration is **platt** (journal 2026-12-03) to avoid the
  isotonic step-function discretisation seen in D2.

The whole E1 cost / calibration / threshold machinery (``attach_costs_v2``,
``conditional_returns``, ``select_threshold_v2``, ``fit_calibration``) is
reused so a D3 artifact is a drop-in for the metric judge and keeps the RULES
``single code`` rule.

Determinism: the panel is built with numpy, aligned to dataset rows by global
row index (no RNG); every torch fit sets the seed and
``torch.use_deterministic_algorithms(True)``, runs with a fixed batch order, a
single thread and an explicit math attention path (no fused SDPA), so a repeat
fit produces byte-identical weights (``state_dict`` SHA256 is recorded) and a
repeat ensemble run byte-identical ``predictions.parquet`` (proven by the
tests / CPU smoke).

Pure module: no I/O, no config-file reads, no network, no tokens; CUDA is the
default training device with a hard fail-fast when requested but unavailable
(RULES 6 -- never a silent CPU fallback).
"""
from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Sequence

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
from nn_robot.models.tcn_v3 import (
    BARRIER_ORDER,
    PREDICTIONS_SCHEMA_TCN,
    TCN_EXTRA_EXCLUDED,
    TcnTargets,
    _amp_ctx,
    _fixed_batches,
    _state_sha,
    _t1_day,
    barrier_id_map,
    deterministic_torch,
    ensemble_stats,
    gpu_info,
    hazard_nll,
    multitask_loss,
    resolve_device,
    synthetic_tcn_frame,
    time_to_barrier_targets,
    within_day_pr_auc,
)
from nn_robot.models.trees_v3 import feature_columns_v3

logger = logging.getLogger("attention_v3")

#: Panels are day-major then family-major: position ``p = day_offset * n_fams + fam``.
#: Extra F3 served columns that are label/meta config and must never become D3
#: feature channels (defense-in-depth, same list as D2 -- ``days_to_expiry`` is
#: excluded via ``feature_meta_excluded`` so it becomes the *embedding* input).
ATTN_EXTRA_EXCLUDED: frozenset[str] = frozenset({
    "tp", "fill_price", "k_sl", "k_tp", "h",
})


# ---------------------------------------------------------------------------
# Configuration (mirrors configs/train_d3.yaml ``train_d3:``; pinned by tests)
# ---------------------------------------------------------------------------


class AttnV3Config(BaseModel):
    """Whole ``train_d3`` block of configs/train_d3.yaml."""

    # --- panel builder ---
    window: int = 8                       # last W decision days <= D of the full 16-family panel
    cat_column: str = "cluster"
    n_d2e_bins: int = 32                  # quantile bins of days_to_expiry (fitted on train)
    # --- architecture ---
    d_model: int = 128
    layers: int = 3                        # 2-3 transformer layers (spec)
    n_heads: int = 4
    dim_feedforward: int = 512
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
    # --- F3 feature contract (never channels: labels/meta/costs + days_to_expiry) ---
    feature_meta_excluded: tuple[str, ...] = ()
    include_na_flags: bool = True
    # --- validation / decision (reused E1 machinery) ---
    walk_forward: WfCvV2Config = Field(default_factory=WfCvV2Config)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    threshold: ThresholdV2Config = Field(default_factory=ThresholdV2Config)
    baselines: BaselinesV2Config = Field(default_factory=BaselinesV2Config)


# ---------------------------------------------------------------------------
# Panel layout: causal mask (row-independent over time) + position maps
# ---------------------------------------------------------------------------


def n_panel_positions(window: int, n_families: int) -> int:
    return int(window) * int(n_families)


def family_of_position(p: int, n_families: int) -> int:
    return int(p) % int(n_families)


def day_offset_of_position(p: int, n_families: int) -> int:
    return int(p) // int(n_families)


def causal_mask_allowed(window: int, n_families: int) -> np.ndarray:
    """``[L, L]`` bool: position ``q`` (query) may attend to position ``k``.

    Causal over time only: ``day_offset(k) <= day_offset(q)`` (a day never
    sees the future). Cross-sectional attention inside a day is unconstrained.
    Because the panel is day-major that is exactly ``row[k] <= row[q]``.
    """
    L = n_panel_positions(window, n_families)
    q_day = np.arange(L) // int(n_families)            # [L]
    return (q_day[:, None] >= q_day[None, :])          # [L, L] bool


# ---------------------------------------------------------------------------
# Panel preprocessor + builder (PIT: tokens are <= D rows, features are PIT)
# ---------------------------------------------------------------------------


def fit_panel_preprocessor(
    dataset: pd.DataFrame,
    feature_names: Sequence[str],
    families: dict[str, str],
    cat_column: str,
    window: int,
    n_d2e_bins: int = 32,
) -> dict[str, Any]:
    """Fit the D3 panel preprocessor on the *train* segment only.

    Per-channel statistics (median / std) are computed on ``segment == 'train'``
    rows (fitted transformation -- no val/test information). The family id map
    is built from the **full** dataset's sorted asset codes (a PIT-known
    identity label, like the cluster vocab in D2); absent families are the last
    id. ``days_to_expiry`` quantile edges (PIT) are fitted on train when the
    column exists, else a constant single-bin mapping is stored. Returns a
    picklable dict consumed by :func:`build_panel`.
    """
    feats = [str(c) for c in feature_names]
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if n_d2e_bins < 1:
        raise ValueError(f"n_d2e_bins must be >= 1, got {n_d2e_bins}")
    for drop in (cat_column, "days_to_expiry"):
        if str(drop) in feats:
            feats = [c for c in feats if c != str(drop)]
    tr = dataset[dataset["segment"].astype(str) == "train"]
    med: list[float] = []
    std: list[float] = []
    for c in feats:
        v = pd.to_numeric(tr[c], errors="coerce").to_numpy(dtype=np.float64)
        m = float(np.nanmedian(v)) if len(v) else float("nan")
        s = float(np.nanstd(v)) if len(v) else float("nan")
        med.append(0.0 if not np.isfinite(m) else m)
        std.append(1.0 if not (np.isfinite(s) and s > 1e-9) else s)

    family_names = sorted({str(a) for a in families.values()})
    family_id = {a: i for i, a in enumerate(family_names)}

    cats = sorted({str(v) for v in dataset[cat_column].astype(str).unique()
                   if not pd.isna(v)}) if cat_column in dataset.columns else []
    cat_id = {c: i for i, c in enumerate(cats)}

    # days_to_expiry quantile edges (train only, PIT); NaN -> bin 0. Stored as
    # a plain numpy array so the preprocessor stays picklable (joblib).
    inner = np.zeros(0, dtype=np.float64)
    if "days_to_expiry" in dataset.columns:
        tr_d2e = pd.to_numeric(tr["days_to_expiry"], errors="coerce").dropna()
        edges = np.sort(np.unique(np.asarray(
            tr_d2e.quantile(np.linspace(0.0, 1.0, int(n_d2e_bins) + 1)),
            dtype=np.float64))) if len(tr_d2e) else np.array([], dtype=np.float64)
        if len(edges) > 2:
            inner = np.unique(edges[1:-1])
        elif len(edges) > 0:
            inner = edges[:1]

    return {
        "kind": "attn",
        "feature_names": list(feats),
        "cat_column": str(cat_column),
        "categories": cats,
        "cat_id": cat_id,
        "families": family_names,
        "family_id": family_id,
        "median": np.asarray(med, dtype=np.float64),
        "std": np.asarray(std, dtype=np.float64),
        "window": int(window),
        "n_d2e_bins": int(n_d2e_bins),
        "d2e_bin_edges": inner,
    }


def _d2e_to_bin(v: np.ndarray, edges: np.ndarray, n_bins: int) -> np.ndarray:
    """Map days-to-expiry values to bucket ids (bin 0 == missing/NaN).

    Deterministic and picklable (no closures): ``edges`` is the fitted sorted
    threshold vector stored in the preprocessor.
    """
    v = np.asarray(v, dtype=np.float64)
    finite = np.isfinite(v)
    edges = np.asarray(edges, dtype=np.float64)
    if len(edges) == 0:
        return np.zeros(v.shape, dtype=np.int64)
    b = np.searchsorted(edges, np.where(finite, v, -1e18), side="left")
    b = np.clip(b, 0, max(1, int(n_bins)) - 1)
    return np.where(finite, b, 0).astype(np.int64)


def build_panel(
    dataset: pd.DataFrame,
    pp: dict[str, Any],
    sec2asset: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic sparse panel tensors aligned to ``dataset`` rows.

    Returns ``(P, pres, family_pos, cat_ids, d2e_ids, pos_rows)``:

    - ``P`` float32 ``[n, L, C]``: standardized tokens (``(x-med)/std``, NaN ->
      train median == 0; absent positions -> 0). Position ``p = j*16 + f`` is
      family ``f`` on day offset ``j`` (``0`` = oldest in window, ``W-1`` = the
      row's own day ``D``).
    - ``pres`` bool ``[n, L]``: absence mask (True = a front contract row exists
      for that ``(day, family)``).
    - ``family_pos`` int64 ``[L]``: family id of each position (row-independent).
    - ``cat_ids`` int64 ``[n, L]`` / ``d2e_ids`` int64 ``[n, L]``: cluster /
      days-to-expiry-bucket id per occupied position (0 on absent).
    - ``pos_rows`` int64 ``[n]``: query position of each row (its own family at
      day ``D`` -- always present because the row itself is that token).

    Pure (no RNG); PIT by construction -- every occupied position is a row with
    ``day <=`` the query's day, and the F3 features are ``<= day-1``.
    """
    frame = dataset.reset_index(drop=True)
    n = len(frame)
    w = int(pp["window"])
    fam_names = pp["families"]
    n_fams = max(1, len(fam_names))
    L = n_panel_positions(w, n_fams)
    med = np.asarray(pp["median"], dtype=np.float64)
    std = np.asarray(pp["std"], dtype=np.float64)

    mats: list[np.ndarray] = []
    for c in pp["feature_names"]:
        v = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=np.float64)
        v = np.where(np.isfinite(v), v, med[len(mats)])
        mats.append((v - med[len(mats)]) / std[len(mats)])
    feats = np.column_stack(mats).astype(np.float32)          # [n, C]

    assets = np.asarray(
        [sec2asset.get(str(c), "") for c in frame["contract_id"]], dtype=object)
    fam_row = np.asarray(
        [pp["family_id"].get(str(a), len(fam_names) - 1) for a in assets],
        dtype=np.int64)

    day = pd.DatetimeIndex(pd.to_datetime(frame["day"], errors="coerce")).normalize()
    day_values = np.unique(day.to_numpy(dtype="datetime64[ns]"))
    ords = np.searchsorted(day_values, day.to_numpy(dtype="datetime64[ns]"))

    ci = pp["cat_column"]
    cat_row = np.asarray(
        [pp["cat_id"].get(str(v), len(pp["categories"]) - 1)
         for v in frame[ci].astype(str)]) if ci in frame.columns \
        else np.zeros(n, dtype=np.int64)
    if "days_to_expiry" in frame.columns:
        d2e_vals = pd.to_numeric(frame["days_to_expiry"], errors="coerce").to_numpy(
            dtype=np.float64)
    else:
        d2e_vals = np.full(n, np.nan)
    d2e_row = _d2e_to_bin(d2e_vals, pp.get("d2e_bin_edges"), int(pp["n_d2e_bins"]))

    # --- (day, family) -> row block lookup; at most one row per cell (asserted)
    keys = ords * n_fams + fam_row
    uniq_keys, uniq_first = np.unique(keys, return_index=True)
    if len(uniq_keys) != n:
        raise ValueError(
            "build_panel: duplicate (day, family) rows in the panel input; "
            "the sparse-panel contract needs at most one front row per family/day")
    blk = np.full((len(day_values), n_fams), -1, dtype=np.int64)
    blk.ravel()[uniq_keys] = uniq_first

    # --- window day offsets base[j] = ordinal of day D-(W-1-j); < 0 -> absent
    j = np.arange(w)
    base = ords[:, None] - (w - 1 - j)[None, :]             # [n, W]
    base_valid = base >= 0
    base_safe = np.where(base_valid, base, 0)
    fam_grid = np.arange(n_fams)[None, None, :]
    g = blk[base_safe[:, :, None], np.broadcast_to(fam_grid, (n, w, n_fams))]  # [n, W, F]
    present = base_valid[:, :, None] & (g >= 0)             # [n, W, F]
    g_safe = np.where(present, g, 0)
    flat_g = g_safe.reshape(n, L)                            # [n, L]

    P = np.take(feats, flat_g, axis=0).astype(np.float32)    # [n, L, C]
    pres = present.reshape(n, L)
    P = np.where(pres[:, :, None], P, np.float32(0.0))

    cat_ids = np.take(cat_row, flat_g, axis=0)
    cat_ids = np.where(pres, cat_ids, 0).astype(np.int64)
    d2e_ids = np.take(d2e_row, flat_g, axis=0)
    d2e_ids = np.where(pres, d2e_ids, 0).astype(np.int64)

    family_pos = (np.tile(np.arange(n_fams), w)).astype(np.int64)   # [L]
    pos_rows = ((w - 1) * n_fams + fam_row).astype(np.int64)        # [n] query
    return P, pres, family_pos, cat_ids, d2e_ids, pos_rows


def panel_day_dates(dataset: pd.DataFrame, pp: dict[str, Any]) -> np.ndarray:
    """``[n, W]`` ``datetime64[ns]`` day of each window offset (``NaT`` = padding).

    Mirrors :func:`build_panel` ordering for the no-lookahead date asserts
    (position ``(W-1, f)`` is the row's own day). Pure.
    """
    frame = dataset.reset_index(drop=True)
    n = len(frame)
    w = int(pp["window"])
    day = pd.DatetimeIndex(pd.to_datetime(frame["day"], errors="coerce")).normalize()
    arr = day.to_numpy(dtype="datetime64[ns]")
    day_values = np.unique(arr)
    ords = np.searchsorted(day_values, arr)
    j = np.arange(w)
    base = ords[:, None] - (w - 1 - j)[None, :]
    valid = base >= 0
    safe = np.where(valid, base, 0)
    dates = day_values[safe]                                  # [n, W]
    out = np.full((n, w), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    out[valid] = dates[valid]
    return out


# ---------------------------------------------------------------------------
# Model: sparse causal self-attention over the day panel with multi-task heads
# ---------------------------------------------------------------------------


class _SelfAttn(nn.Module):
    """Explicit multi-head self-attention (math path: matmul + softmax).

    Kept manual (not ``nn.MultiheadAttention``) so the run is deterministic
    under ``torch.use_deterministic_algorithms(True)`` on both CPU and CUDA
    (no fused SDPA / flash backend). ``mask`` is an additive ``[B, L, L]``
    float tensor (``0.0`` allowed, very negative forbidden).
    """

    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.qkv = nn.Linear(int(d), 3 * int(d))
        self.out = nn.Linear(int(d), int(d))
        self.n_heads = int(n_heads)
        self.dh = max(1, int(d) // int(n_heads))
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        # x: [B, L, d]
        B, L, d = x.shape
        qkv = (self.qkv(x).reshape(B, L, 3, self.n_heads, self.dh)
               .permute(2, 0, 3, 1, 4))                    # [3, B, H, L, dh]
        q, k, v = qkv[0], qkv[1], qkv[2]
        s = (q @ k.transpose(-1, -2)) / float(self.dh) ** 0.5   # [B, H, L, L]
        if mask is not None:
            s = s + mask[:, None, :, :]
        a = torch.softmax(s, dim=-1)
        o = (a @ v).transpose(1, 2).reshape(B, L, -1)      # [B, L, d]
        return self.drop(self.out(o))


class AttnBlock(nn.Module):
    """One pre-norm transformer block: self-attention + FFN, residual + LayerNorm."""

    def __init__(self, d: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(int(d))
        self.attn = _SelfAttn(d, n_heads, dropout)
        self.norm2 = nn.LayerNorm(int(d))
        self.ff = nn.Sequential(
            nn.Linear(int(d), int(dim_ff)),
            nn.ReLU(inplace=False),
            nn.Dropout(float(dropout)),
            nn.Linear(int(dim_ff), int(d)),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, mask)
        x = x + self.ff(self.norm2(x))
        return x


class AttentionV3(nn.Module):
    """Sparse causal self-attention over the day-D family panel.

    Input projections + learned embeddings (family / cluster / days-to-expiry /
    day-offset) are summed into the token stream; ``layers`` pre-norm transformer
    blocks run causal-masked (per-batch additivity mask from ``pres``); the
    query token's hidden state (row's own family at day ``D``) feeds the four
    heads: ``y`` (logit), ``r``, ``barrier`` (logits, ``n_barrier``),
    ``hazard`` (logits, ``hazard_bins``).
    """

    def __init__(
        self,
        n_channels: int,
        n_families: int,
        n_cats: int,
        n_d2e_bins: int,
        window: int,
        d_model: int,
        layers: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float,
        n_barrier: int,
        n_hazard_bins: int,
    ):
        super().__init__()
        d_model = int(d_model)
        self.window = int(window)
        self.n_families = max(1, int(n_families))
        L = n_panel_positions(self.window, self.n_families)
        self.L = L
        self.input_proj = nn.Linear(int(n_channels), d_model)
        self.family_emb = nn.Embedding(max(1, int(n_families)), d_model)
        self.cluster_emb = nn.Embedding(max(1, int(n_cats)), d_model)
        self.d2e_emb = nn.Embedding(max(1, int(n_d2e_bins)), d_model)
        day_pos = torch.arange(L, dtype=torch.int64) // self.n_families
        self.day_emb = nn.Embedding(int(window), d_model)
        self.register_buffer("day_pos", day_pos)
        self.register_buffer(
            "causal", torch.from_numpy(
                causal_mask_allowed(self.window, self.n_families)))
        self.register_buffer(
            "eye", torch.eye(L, dtype=torch.bool))
        self.blocks = nn.ModuleList([
            AttnBlock(d_model, int(n_heads), int(dim_feedforward),
                      float(dropout))
            for _ in range(int(layers))
        ])
        self.head_y = nn.Linear(d_model, 1)
        self.head_r = nn.Linear(d_model, 1)
        self.head_barrier = nn.Linear(d_model, int(n_barrier))
        self.head_hazard = nn.Linear(d_model, int(n_hazard_bins))

    def forward(
        self,
        x: torch.Tensor,
        pres: torch.Tensor,
        family_pos: torch.Tensor,
        cat: torch.Tensor,
        d2e: torch.Tensor,
        pos_rows: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """One forward pass for a batch of rows.

        ``x`` [B, L, C]; ``pres`` [B, L] bool (absent token == masked both as
        query and as key); ``family_pos`` [L] (row-independent); ``cat``/``d2e``
        [B, L] int; ``pos_rows`` [B] int query positions (always present).
        """
        B, L, _ = x.shape
        h = self.input_proj(x)
        h = h + self.family_emb(family_pos)
        h = h + self.cluster_emb(cat)
        h = h + self.d2e_emb(d2e)
        h = h + self.day_emb(self.day_pos)
        mask = self._additive_mask(pres)
        for blk in self.blocks:
            h = blk(h, mask)
        z = h[torch.arange(B, device=h.device), pos_rows]
        return {
            "y": self.head_y(z).squeeze(-1),
            "r": self.head_r(z).squeeze(-1),
            "barrier": self.head_barrier(z),
            "hazard": self.head_hazard(z),
        }

    def _additive_mask(self, pres: torch.Tensor) -> torch.Tensor:
        """``[B, L, L]`` additive attention mask.

        Query ``q`` may attend to key ``k`` iff ``q`` and ``k`` are present and
        causal (``day(k) <= day(q)``). Self is always allowed so a (never-read)
        absent query token does not produce an all-``-inf`` softmax row.
        """
        allowed = (self.causal & pres[:, None, :] & pres[:, :, None])
        allowed = allowed | self.eye.to(allowed.device)
        # additive float mask: 0.0 allowed, very negative forbidden (never -inf
        # so softmax rows stay finite even for an all-self-allowed row).
        return torch.where(allowed, 0.0, -1e9)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


# ---------------------------------------------------------------------------
# Training / inference helpers
# ---------------------------------------------------------------------------


def fit_attn_model(
    dataset: pd.DataFrame,
    pp: dict[str, Any],
    P: np.ndarray,
    pres: np.ndarray,
    family_pos: np.ndarray,
    cat_ids: np.ndarray,
    d2e_ids: np.ndarray,
    pos_rows: np.ndarray,
    tgts: TcnTargets,
    cfg: AttnV3Config,
    seed: int,
    device: str,
    row_mask: np.ndarray,
    weights: np.ndarray,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fit one D3 model on ``row_mask`` rows (train only) with inner early
    stopping on the last ``early_stopping_eval_frac`` train *days*.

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
        raise ValueError("D3 fit subset is empty (no train rows left)")
    if not np.isfinite(weights[fit_idx]).all():
        raise ValueError("D3 sample weights must be finite on the fit subset")

    y_arr = np.array(tgts.y, dtype=np.int64)
    n_pos = int((y_arr[fit_idx] == 1).sum())
    n_neg = int(fit_idx.sum()) - n_pos
    if n_pos == 0:
        raise ValueError("D3 fit subset has no positives for the y head")
    pos_w = (cfg.y_pos_weight if cfg.y_pos_weight is not None
             else n_neg / max(1, n_pos))

    n_channels = int(P.shape[2])
    n_fams = int(pp["families"] and len(pp["families"])) or 1
    n_cats = max(1, int(len(pp["categories"])))

    p_all = torch.from_numpy(np.ascontiguousarray(P)).to(device)
    pres_all = torch.from_numpy(np.ascontiguousarray(pres)).to(device)
    fam_all = torch.from_numpy(np.ascontiguousarray(family_pos)).to(device)
    cat_all = torch.from_numpy(np.ascontiguousarray(cat_ids)).to(device)
    d2e_all = torch.from_numpy(np.ascontiguousarray(d2e_ids)).to(device)
    pos_all = torch.from_numpy(np.ascontiguousarray(pos_rows)).to(device)
    t_y = torch.from_numpy(np.ascontiguousarray(y_arr)).to(device)
    t_r = torch.from_numpy(np.ascontiguousarray(tgts.r.astype(np.float64))).to(device)
    t_b = torch.from_numpy(np.ascontiguousarray(tgts.barrier_id)).to(device)
    t_dur = torch.from_numpy(np.ascontiguousarray(tgts.dur_bin)).to(device)
    t_ev = torch.from_numpy(np.ascontiguousarray(tgts.event)).to(device)
    w_all = torch.from_numpy(np.ascontiguousarray(weights.astype(np.float64))).to(device)
    # NOTE(P6-FIX): the fit rows' GLOBAL indices (chunk slices of `fit_idx`) can
    # exceed len(fit_idx) on real data (train rows scattered across families), so
    # `w_fit` stays full-length to be indexed by global row indices. Normalizing
    # by the fit-subset mean keeps the same relative scale as the D2 reference.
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
        model = AttentionV3(
            n_channels, n_fams, n_cats, int(pp["n_d2e_bins"]), cfg.window,
            cfg.d_model, cfg.layers, cfg.n_heads, cfg.dim_feedforward,
            cfg.dropout, len(cfg.barrier_classes), cfg.hazard_bins)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr),
                                weight_decay=float(cfg.weight_decay))
        for epoch in range(int(cfg.max_epochs)):
            model.train()
            epoch_loss = 0.0
            for chunk in batches:
                opt.zero_grad(set_to_none=True)
                with _amp_ctx(device, bool(cfg.amp_bf16)):
                    out = model(
                        p_all[chunk], pres_all[chunk], fam_all, cat_all[chunk],
                        d2e_all[chunk], pos_all[chunk])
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
                    with _amp_ctx(device, bool(cfg.amp_bf16)):
                        oev = model(
                            p_all[eval_rows], pres_all[eval_rows], fam_all,
                            cat_all[eval_rows], d2e_all[eval_rows], pos_all[eval_rows])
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
        "amp_bf16": bool(cfg.amp_bf16 and device.startswith("cuda")),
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
    return model, info


def predict_attn(
    model: nn.Module,
    P: np.ndarray,
    pres: np.ndarray,
    family_pos: np.ndarray,
    cat_ids: np.ndarray,
    d2e_ids: np.ndarray,
    pos_rows: np.ndarray,
    cfg: AttnV3Config,
    device: str,
    batch_size: int | None = None,
) -> np.ndarray:
    """``P(y=1) = sigmoid(y_head)`` per row (eval mode, no gradient)."""
    bs = int(batch_size or max(1, cfg.batch_size))
    model.eval()
    out = np.empty(len(P), dtype=np.float64)
    fam_all = torch.from_numpy(np.ascontiguousarray(family_pos)).to(device)
    with torch.no_grad():
        for s in range(0, len(P), bs):
            e = min(s + bs, len(P))
            xb = torch.from_numpy(np.ascontiguousarray(P[s:e])).to(device)
            pb = torch.from_numpy(np.ascontiguousarray(pres[s:e])).to(device)
            cb = torch.from_numpy(np.ascontiguousarray(cat_ids[s:e])).to(device)
            db = torch.from_numpy(np.ascontiguousarray(d2e_ids[s:e])).to(device)
            rb = torch.from_numpy(np.ascontiguousarray(pos_rows[s:e])).to(device)
            with _amp_ctx(device, bool(cfg.amp_bf16 and device.startswith("cuda"))):
                o = model(xb, pb, fam_all, cb, db, rb)
            out[s:e] = torch.sigmoid(o["y"].float()).detach().cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# Purged WFCV (OOF) for one seed
# ---------------------------------------------------------------------------


def wfcv_attn(
    dataset: pd.DataFrame,
    pp: dict[str, Any],
    P: np.ndarray,
    pres: np.ndarray,
    family_pos: np.ndarray,
    cat_ids: np.ndarray,
    d2e_ids: np.ndarray,
    pos_rows: np.ndarray,
    tgts: TcnTargets,
    cfg: AttnV3Config,
    seed: int,
    device: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """OOF ``P(y=1)`` per train row (NaN on skipped folds) + fold results."""
    seg = dataset["segment"].astype(str).to_numpy()
    tr_rows = np.flatnonzero(seg == "train")
    oof = np.full(len(tr_rows), np.nan, dtype=np.float64)
    pos_map = {int(v): i for i, v in enumerate(tr_rows)}
    use_weights = bool(cfg.use_sample_weights)
    weights = (sample_weight_v2(dataset, seg == "train") if use_weights
               else np.ones(len(dataset), dtype=np.float64))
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
        _m, _i = fit_attn_model(dataset, pp, P, pres, family_pos, cat_ids,
                                d2e_ids, pos_rows, tgts, cfg, seed, device,
                                train_mask, weights)
        p = predict_attn(_m, P[ev_idx], pres[ev_idx], family_pos,
                         cat_ids[ev_idx], d2e_ids[ev_idx], pos_rows[ev_idx],
                         cfg, device)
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
# Top-level trainer (train+val; test = single power-check, never selection)
# ---------------------------------------------------------------------------


@dataclass
class FitResultAttnV3:
    """Everything a D3 training run produced, serialisable."""

    seeds: list[int]
    model_ensemble: list[Any]                 # per-seed final D3 modules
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
    #: D2 degenerate-calibration observability (val, calibrated probability).
    n_unique_p_calibrated_val: int = 0
    n_unique_p_raw_val: int = 0
    #: T0 contract + ``p_std`` over every (joined, non-excluded) dataset row.
    predictions: pd.DataFrame | None = None


def train_attn_v3(
    dataset: pd.DataFrame,
    cfg: AttnV3Config,
    *,
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    cost_model: Any,
    feature_columns: Sequence[str] | None = None,
    go_ratios: dict[str, float] | None = None,
) -> FitResultAttnV3:
    """Train + calibrate + threshold the 5-seed D3 ensemble (never test).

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
        raise ValueError(f"M4: D3 feature input leaks label/meta columns: {leak}")
    leak_x = [c for c in ATTN_EXTRA_EXCLUDED if c in feats]
    if leak_x:
        raise ValueError(
            f"M4: D3 feature input leaks frozen-label config columns: {leak_x}")
    if "days_to_expiry" in feats:
        raise ValueError(
            "days_to_expiry must be excluded from D3 feature channels "
            "(it is served as an embedding input; add it to "
            "feature_meta_excluded in configs/train_d3.yaml)")
    dataset, cost_stats = attach_costs_v2(dataset, sec2asset, families,
                                          cost_model, go_ratios=go_ratios)
    num_feats = [c for c in feats if c != cfg.cat_column]
    pp = fit_panel_preprocessor(dataset, num_feats, sec2asset, cfg.cat_column,
                                cfg.window, cfg.n_d2e_bins)
    P, pres, family_pos, cat_ids, d2e_ids, pos_rows = build_panel(
        dataset, pp, sec2asset)
    tgts = _build_targets(dataset, cfg)
    seg = dataset["segment"].astype(str).to_numpy()
    tr_mask = seg == "train"
    va_mask = seg == "val"
    te_mask = seg == "test"
    if not tr_mask.any() or not va_mask.any():
        raise ValueError("train_attn_v3 needs non-empty train and val segments")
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
        oof_s, folds_s = wfcv_attn(
            dataset, pp, P, pres, family_pos, cat_ids, d2e_ids, pos_rows,
            tgts, cfg, seed, device)
        model_s, info_s = fit_attn_model(
            dataset, pp, P, pres, family_pos, cat_ids, d2e_ids, pos_rows,
            tgts, cfg, seed, device, tr_mask, weights)
        p_s = predict_attn(model_s, P, pres, family_pos, cat_ids, d2e_ids,
                           pos_rows, cfg, device)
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
                f"D3 WFCV used_folds < {cfg.walk_forward.require_used_folds} "
                f"(seed {seed})")

    ens = ensemble_stats(per_seed_probs)
    p_raw = ens["mean"]
    p_std = ens["std"]
    oof_rows = np.flatnonzero(tr_mask)
    oof_arr = np.column_stack(per_seed_oof)
    valid_oof = np.isfinite(oof_arr)
    counts = np.count_nonzero(valid_oof, axis=1)
    sums = np.where(valid_oof, oof_arr, 0.0).sum(axis=1)
    oof = np.divide(sums, counts, out=np.full(len(counts), np.nan),
                    where=counts > 0)
    finite = np.isfinite(oof)
    if int(finite.sum()) < 2:
        raise ValueError("too few finite D3 OOF predictions to calibrate")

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

    n_unique_cal_val = int(np.unique(np.round(val_cal, 8)).size) if len(val_cal) else 0
    val_p_raw = p_raw[va_mask]
    n_unique_raw_val = int(np.unique(np.round(val_p_raw, 8)).size) if len(val_p_raw) else 0

    ensemble_uncertainty = {
        "mean_p_std": float(np.nanmean(p_std)),
        "pct90_p_std": float(np.nanquantile(p_std, 0.90)),
        "max_p_std": float(np.nanmax(p_std)),
        "n_seeds": int(len(cfg.seeds)),
    }
    run_time = time.perf_counter() - t0
    return FitResultAttnV3(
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
        n_unique_p_calibrated_val=n_unique_cal_val,
        n_unique_p_raw_val=n_unique_raw_val,
        predictions=pred_frame,
    )


def _train_weights(dataset: pd.DataFrame, use: bool) -> np.ndarray:
    """``au*cls_w`` on train rows when requested, else an all-ones array."""
    if not use:
        return np.ones(len(dataset), dtype=np.float64)
    return sample_weight_v2(dataset, dataset["segment"].astype(str) == "train")


def _build_targets(dataset: pd.DataFrame, cfg: AttnV3Config) -> TcnTargets:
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
    cfg: AttnV3Config, val_cal: np.ndarray, val_cost_ok: np.ndarray,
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


__all__ = [
    # config / constants
    "AttnV3Config", "ATTN_EXTRA_EXCLUDED", "PREDICTIONS_SCHEMA_TCN",
    # panel layout
    "n_panel_positions", "family_of_position", "day_offset_of_position",
    "causal_mask_allowed",
    # panel builder (PIT)
    # panel builder (PIT)
    "fit_panel_preprocessor", "build_panel", "panel_day_dates",
    # model / losses
    "AttentionV3", "_SelfAttn", "AttnBlock",
    "fit_attn_model", "predict_attn",
    # CV / ensemble
    "wfcv_attn",
    # top-level
    "FitResultAttnV3", "train_attn_v3",
    # re-export (T0 contract + D2 helpers/device/gpu)
    "PREDICTIONS_SCHEMA_V2", "resolve_device", "gpu_info",
    "synthetic_tcn_frame",
]
