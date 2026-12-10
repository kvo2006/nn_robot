r"""E2 LP-Event-Net (PLAN-20261210h, wave E2; pre-reg T-20261210-10).

Goal: the event loop must produce an OOF decision portfolio with
``hit >= 0.70 ∧ EV >= 0.72R ∧ n >= 100 ∧ ECE <= 0.05 ∧ CI LB(EV) > 0.30 ∧
Δ to the same-engine blind >= +0.10R ∧ placebo (within-day hit permutation)
real hit >= q99``.  The kill is ``EV < 0.50R`` -> event-loop insufficient.

Contract (must, mirrors the pre-reg block in ``docs/experiments/TRIALS.md``):

* Input: the frozen E2 dataset parquet (``data/processed/events_e2/<run>/``),
  whose payload sha256 is asserted against the committed run.json.  Feature
  columns are PIT ``<= d_lb`` only (``TABULAR_FEATURES``) plus the two
  1m-paths of ``d_lb`` (``path_day`` len 128, ``path_eve`` len 64, each with a
  separate mask; the mask signals emptiness, never a sentinel price).
* Targets per ``(b, exit_variant)``: ``hit_b`` (TP-first before SL on the
  first-passage engine), ``net_r = r_mult_b_{exit} - cost_R``.
* CV: purged chronological CPCV K=5 on ``d_ex``.  Fold k validates ``d_ex`` in
  the k-th chronological day bucket; trains on events with ``d_ex < fold start``
  and ``d_lb < fold start`` (feature-day strictly before the validation window,
  pre-reg).  Fold 0 (earliest) has no training data -> dropped, so OOF is the
  concatenation over folds 1..K-1.  Early stopping uses the fold's own
  validation window (pre-reg: "early-stop по OOF-fold").
* Model ``EventEvNet``: MLP event embedding (normalized tabular + NaN flags) +
  a small causal TCN over ``path_day`` and a separate one over ``path_eve``
  (mask-weighted mean pooling) + same-day cross-sectional attention across the
  events sharing ``d_ex`` (max 13; identity for a singleton) + 3 heads
  (``r_hat``, ``p_hat = sigmoid``, ``sigma_hat = softplus``).
  Loss = lambda_ev*hinge-EV + lambda_bce*BCE + lambda_r*MSE(r_hat, net_r) +
  lambda_sig*MSE(sigma^2, resid^2) + lambda_ece*soft-ECE.
* Decision: ``EV_hat = p_hat*b - (1 - p_hat) - cost_R``; rank ``EV_hat/sigma``;
  select ``EV_hat > 0``; local caps ``<= 1 per (d_ex, secid)`` and
  ``<= cap_per_day`` per ``d_ex`` (RULES 8: 3 positions), global rate cap
  ``round(rate_per_month/21 * n_days)``.
* ``b`` and exit price are chosen **by OOF, not by val** (max OOF EV over the
  20 rendered configs = 5 seeds x 2 b x 2 exit).
* Determinism: ``torch.use_deterministic_algorithms(True)``, fixed seeds
  ``{7,11,15,19,23}``, bf16 AMP on CUDA (fp32 on CPU), full-batch (no shuffle),
  byte-stable artifact sha256.
* Baseline control: LightGBM BCE on the tabular features with the same
  decision/portfolio (pre-reg (a)).

Pure module: no I/O except ``load_event_frame``; CUDA is the default training
device with a hard fail-fast when unavailable (RULES 6).
"""
from __future__ import annotations

import hashlib
import logging
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from pydantic import BaseModel, Field

logger = logging.getLogger("event_ev")

PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: Tabular PIT features (dataset columns). ``main_ret_dlb`` is subsumed by the
#: full-day 1m-path (``path_day``) and is not duplicated as a scalar (doc).
TABULAR_FEATURES: tuple[str, ...] = (
    "dyield", "sigma", "regularity_code", "ln_isssize",
    "value_20", "volume_20", "numtrades_20", "amihud_20", "liquid20",
    "pre_g5", "pre_g20", "dist52", "mkt_ret_20", "mkt_vol_20",
    "ex_month", "ex_dow", "mn_cal", "gap_1m", "eve_avail",
)

MODEL_VERSION = "ev-e2-net-1"

DEFAULT_EVENT_EV_YAML = "configs/event_ev.yaml"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
class CvConfig(BaseModel):
    n_folds: int = Field(default=5, ge=3, le=10)
    # feature-day purge (pre-reg exact): train event kept iff
    # ``d_lb_ord < fold_val_start_ord - purge_days``.  0 == pre-reg wording
    # ("max feature-day события = d_lb < 1-й торговый день валидации").
    purge_days: int = Field(default=0, ge=0, le=60)


class NetConfig(BaseModel):
    mlp_hidden: int = Field(default=64, ge=16, le=256)
    d_model: int = Field(default=64, ge=16, le=256)
    tcn_channels: int = Field(default=32, ge=8, le=128)
    tcn_layers: int = Field(default=4, ge=1, le=8)
    tcn_kernel: int = Field(default=5, ge=2, le=13)
    dropout: float = Field(default=0.1, ge=0.0, le=0.9)


class TrainConfig(BaseModel):
    lr: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-5, ge=0.0)
    epochs: int = Field(default=60, ge=5, le=500)
    early_stop_patience: int = Field(default=8, ge=2, le=60)
    lambda_ev: float = Field(default=1.0, ge=0.0)
    lambda_bce: float = Field(default=1.0, ge=0.0)
    lambda_r: float = Field(default=1.0, ge=0.0)
    lambda_sig: float = Field(default=0.5, ge=0.0)
    lambda_ece: float = Field(default=1.0, ge=0.0)
    ece_n_bins: int = Field(default=10, ge=3, le=50)
    ece_tau: float = Field(default=0.1, gt=0.0)


class GateConfig(BaseModel):
    hit_min: float = Field(default=0.70, gt=0.0, lt=1.0)
    ev_min: float = Field(default=0.72, gt=0.0)
    n_min: int = Field(default=100, ge=30)
    ece_max: float = Field(default=0.05, gt=0.0)
    ece_n_bins: int = Field(default=10, ge=3, le=50)
    ci_lb_low: float = Field(default=0.30, gt=-10.0)
    ci_boot_b: int = Field(default=2000, ge=100, le=20000)
    ci_seed: int = Field(default=20261210, ge=0)
    delta_blind_low: float = Field(default=0.10, gt=-10.0)
    placebo_perm: int = Field(default=1000, ge=100, le=20000)


class EventEvModelConfig(BaseModel):
    """Model config; reads the same ``event_ev`` YAML section as the dataset."""
    dataset_run: str = "RUN-20261210-E2DS1"
    shares_candles_root: str = \
        "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
    commission_pct_side: float = Field(default=0.0005, gt=0.0, lt=0.01)
    roll_window_days: int = Field(default=20, ge=2, le=252)
    roll_min_valid: int = Field(default=5, ge=1, le=60)
    geometries: tuple[float, ...] = (1.0, 1.5)
    exit_variants: tuple[str, ...] = ("main", "eve")
    path_day_len: int = Field(default=128, ge=16, le=512)
    path_eve_len: int = Field(default=64, ge=8, le=256)
    n_seeds: int = Field(default=5, ge=1, le=10)
    seeds: tuple[int, ...] = (7, 11, 15, 19, 23)
    cv: CvConfig = CvConfig()
    net: NetConfig = NetConfig()
    train: TrainConfig = TrainConfig()
    gate: GateConfig = GateConfig()
    kill_ev_low: float = Field(default=0.50, gt=0.0)
    cap_per_day: int = Field(default=3, ge=1, le=10)
    rate_per_month: float = Field(default=10.0, gt=0.0, le=60.0)
    device: str = "cuda"

    @classmethod
    def from_yaml(cls, path: Any = None) -> "EventEvModelConfig":
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_EVENT_EV_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "event_ev" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'event_ev' key")
        flat = raw["event_ev"]
        if not isinstance(flat, dict):
            raise ValueError(f"{cfg_path}: 'event_ev' must be a mapping")
        # shared geometry/cost/path fields live flat in 'event_ev'; the
        # model-only fields (cv/net/train/gate/seeds/caps/...) live in the
        # nested 'model' block.  Dataset-only keys are ignored by pydantic.
        merged = dict(flat)
        mblk = flat.get("model")
        if isinstance(mblk, dict):
            merged.update(mblk)
        return cls.model_validate(merged)


# ---------------------------------------------------------------------------
# CUDA / determinism helpers
# ---------------------------------------------------------------------------
def cuda_available_torch() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def resolve_device(cfg_device: str) -> str:
    d = str(cfg_device).strip().lower()
    if d.startswith("cuda") and not cuda_available_torch():
        raise RuntimeError(
            "event_ev: device='cuda' requested but CUDA unavailable "
            "(RULES 6 -- no silent CPU fallback)")
    return d


def enable_determinism() -> None:
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@contextmanager
def autocast_ctx(device: str):
    if device.startswith("cuda"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------
@dataclass
class PrepData:
    frame: pd.DataFrame
    tab: np.ndarray           # (N, n_tab) raw features (may contain NaN)
    tab_nan: np.ndarray       # (N, n_tab) isna flags (0/1)
    day: np.ndarray           # (N, path_day_len) float
    dmask: np.ndarray         # (N, path_day_len) 0/1
    eve: np.ndarray           # (N, path_eve_len) float
    emask: np.ndarray         # (N, path_eve_len) 0/1
    d_ex_ord: np.ndarray      # int64 day-since-epoch
    d_lb_ord: np.ndarray      # int64 day-since-epoch


def load_event_frame(dataset_run: str,
                     root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Read the frozen E2 dataset parquet and verify its manifest sha."""
    data_dir = root / "data" / "processed" / "events_e2" / dataset_run
    parquet = data_dir / "events_e2.parquet"
    if not parquet.exists():
        raise FileNotFoundError(f"E2 dataset not found: {parquet}")
    run_json = data_dir / "run.json"
    if run_json.exists():
        import json
        meta = json.loads(run_json.read_text(encoding="utf-8"))
        declared = meta.get("payload_sha256", "")
        actual = hashlib.sha256(parquet.read_bytes()).hexdigest()
        if declared and actual != declared:
            raise RuntimeError(
                f"E2 dataset sha mismatch: parquet {actual} != run.json "
                f"{declared}")
    return pd.read_parquet(parquet)


def build_prep(frame: pd.DataFrame, cfg: EventEvModelConfig) -> PrepData:
    for c in TABULAR_FEATURES:
        if c not in frame.columns:
            raise KeyError(f"E2 frame missing feature column {c!r}")
    for c in ("path_day", "path_day_mask", "path_eve", "path_eve_mask",
              "d_ex_ord", "d_lb_ord", "cost_R", "seg"):
        if c not in frame.columns:
            raise KeyError(f"E2 frame missing column {c!r}")
    segs = set(frame["seg"].astype(str))
    bad = segs - {"train", "val"}
    if bad:
        raise ValueError(
            f"E2 no-test-leak guard: frame contains segments {sorted(bad)} "
            f"(test must never reach the model)")
    tab = frame[list(TABULAR_FEATURES)].astype(np.float64).to_numpy()
    tab_nan = np.isnan(tab).astype(np.float64)
    day = np.stack(frame["path_day"].to_numpy()).astype(np.float64)
    dmask = np.stack(frame["path_day_mask"].to_numpy()).astype(np.float64)
    eve = np.stack(frame["path_eve"].to_numpy()).astype(np.float64)
    emask = np.stack(frame["path_eve_mask"].to_numpy()).astype(np.float64)
    d_ex_ord = frame["d_ex_ord"].to_numpy(dtype=np.int64)
    d_lb_ord = frame["d_lb_ord"].to_numpy(dtype=np.int64)
    if day.shape[1] != cfg.path_day_len or eve.shape[1] != cfg.path_eve_len:
        raise ValueError("path length mismatch vs config")
    return PrepData(frame, tab, tab_nan, day, dmask, eve, emask,
                    d_ex_ord, d_lb_ord)


def normalize_fold_tab(prep: PrepData, train_idx: np.ndarray,
                       val_idx: np.ndarray,
                       clip: float = 5.0
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Per-fold PIT normalization: train-mean/std imputation + z-score.

    Returns ``(norm_train, norm_val)`` each ``(n, 2*n_tab)``
    [z-value, isna-flag] per feature.  Stats come from ``train_idx`` only.
    """
    tr = prep.tab[train_idx]
    mean = np.nanmean(tr, axis=0)
    std = np.nanstd(tr, axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    out_t = np.zeros((len(train_idx), 2 * prep.tab.shape[1]), dtype=np.float32)
    out_v = np.zeros((len(val_idx), 2 * prep.tab.shape[1]), dtype=np.float32)
    for out, idx in ((out_t, train_idx), (out_v, val_idx)):
        x = prep.tab[idx]
        x = np.where(np.isnan(x), mean[None, :], x)
        z = np.clip((x - mean[None, :]) / std[None, :], -clip, clip)
        out[:, :prep.tab.shape[1]] = z
        out[:, prep.tab.shape[1]:] = prep.tab_nan[idx]
    return out_t, out_v


def purged_cpcv_folds(prep: PrepData, *, n_folds: int, purge_days: int
                      ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological CPCV on ``d_ex`` (pre-reg).  Fold 0 dropped (no train).

    Returns list of ``(train_idx, val_idx)`` for folds 1..n_folds-1.
    """
    uniq = np.unique(prep.d_ex_ord)
    if len(uniq) < n_folds:
        raise ValueError("fewer distinct d_ex than folds")
    buckets = np.array_split(uniq, n_folds)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, n_folds):
        val_days = buckets[k]
        val_start = int(val_days.min())
        val_mask = np.isin(prep.d_ex_ord, val_days)
        # train: resolved strictly before the fold window AND feature day <
        # window start - purge_days (pre-reg conservative purge).
        train_mask = (
            (prep.d_ex_ord < val_start)
            & (prep.d_lb_ord < val_start - purge_days))
        if int(train_mask.sum()) == 0:
            raise RuntimeError(f"fold {k}: empty train set")
        folds.append((np.where(train_mask)[0], np.where(val_mask)[0]))
    return folds


def config_targets(frame: pd.DataFrame, b: float, exit_variant: str
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-config target arrays: (hit, net_r, hit_mask, net_mask)."""
    hit = frame[f"hit_b{b}"].to_numpy(dtype=np.float64)
    rcol = f"r_mult_b{b}_{exit_variant}"
    net_r = (frame[rcol].to_numpy(dtype=np.float64)
             - frame["cost_R"].to_numpy(dtype=np.float64))
    hit_mask = ~np.isnan(hit)
    net_mask = ~np.isnan(net_r)
    return hit, net_r, hit_mask, net_mask


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class _CausalTCN(nn.Module):
    """Causal dilated-conv stack with mask-weighted mean pooling.

    Input ``(B, in_ch, T)`` + mask ``(B, T)`` -> ``(B, channels)``.
    """
    def __init__(self, in_ch: int, channels: int, layers: int, kernel: int,
                 dropout: float):
        super().__init__()
        blocks = []
        ch_in = in_ch
        for i in range(layers):
            dilation = 1 << i
            # causal: pad `(kernel-1)*dilation` on the LEFT only, so the conv
            # is length-preserving (out == T) and never sees the future.
            pad = (kernel - 1) * dilation
            blocks.append(nn.ConstantPad1d((pad, 0), 0.0))
            blocks.append(nn.Conv1d(ch_in, channels, kernel,
                                    dilation=dilation))
            ch_in = channels
            blocks.append(nn.BatchNorm1d(channels))
            blocks.append(nn.ReLU(inplace=True))
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        o = self.blocks(x)                       # (B, ch, T)
        w = mask.unsqueeze(1)                    # (B, 1, T)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)   # (B, 1)
        pooled = (o * w).sum(dim=2) / denom      # (B, ch) ; all-mask-0 -> 0
        return pooled


class EventEvNet(nn.Module):
    """LP-Event-Net: tabular MLP + day/eve TCN + same-day cross-section."""
    def __init__(self, n_tab: int, cfg: NetConfig, path_day_len: int,
                 path_eve_len: int):
        super().__init__()
        self.d_model = cfg.d_model
        self.tab = nn.Sequential(
            nn.Linear(2 * n_tab, cfg.mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_hidden, cfg.d_model),
            nn.ReLU(inplace=True),
        )
        self.day_tcn = _CausalTCN(2, cfg.tcn_channels, cfg.tcn_layers,
                                  cfg.tcn_kernel, cfg.dropout)
        self.day_proj = nn.Linear(cfg.tcn_channels, cfg.d_model)
        self.eve_tcn = _CausalTCN(2, cfg.tcn_channels, cfg.tcn_layers,
                                  cfg.tcn_kernel, cfg.dropout)
        self.eve_proj = nn.Linear(cfg.tcn_channels, cfg.d_model)
        self.fused = nn.Sequential(
            nn.Linear(3 * cfg.d_model, cfg.d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )
        self.r_head = nn.Linear(cfg.d_model, 1)
        self.p_head = nn.Linear(cfg.d_model, 1)
        self.s_head = nn.Linear(cfg.d_model, 1)
        self._path_day_len = path_day_len
        self._path_eve_len = path_eve_len

    def _path_emb(self, tcn, proj, values, mask):
        # values (N, T) -> (N, 2, T) [value, mask]
        x = torch.stack([values, mask], dim=1)
        return proj(tcn(x, mask))

    def forward(self, tab, day, dmask, eve, emask, group_ids):
        tab_emb = self.tab(tab)                       # (N, d_model)
        dy = self._path_emb(self.day_tcn, self.day_proj, day, dmask)
        ev = self._path_emb(self.eve_tcn, self.eve_proj, eve, emask)
        fused = self.fused(torch.cat([tab_emb, dy, ev], dim=1))
        fused = _cross_sec_attention(fused, group_ids)
        r = self.r_head(fused).squeeze(-1)
        p = torch.sigmoid(self.p_head(fused).squeeze(-1))
        s = nn.functional.softplus(self.s_head(fused).squeeze(-1)) + 1e-6
        return r, p, s


def _cross_sec_attention(emb: torch.Tensor,
                         group_ids: torch.Tensor) -> torch.Tensor:
    """Same-day cross-sectional attention (identity for a singleton).

    ``group_ids``: int tensor of length N that is unique per ``d_ex``.
    Deterministic (no RNG); groups are processed in ascending id order.
    """
    out = emb.clone()
    d = emb.shape[1]
    scale = d ** -0.5
    for g in torch.unique(group_ids, sorted=True):
        idx = (group_ids == g).nonzero(as_tuple=False).squeeze(1)
        m = idx.numel()
        if m <= 1:
            continue
        q = emb[idx]                                  # (m, d)
        a = (q @ q.t()) * scale
        a = F.softmax(a, dim=1)
        out[idx] = a @ emb[idx]
    return out


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def event_ev_loss(r, p, s, hit, net_r, hit_mask, net_mask, cost_r, b, cfg):
    """Masked multi-task loss -> dict of scalar tensors.

    ``hit/net_r/cost_r`` are (N,) tensors (NaN where undefined); masks are bool.

    Network heads are produced under bf16 autocast -> cast to fp32 here so all
    loss math is fp32 (torch's ``binary_cross_entropy`` requires matching
    dtypes and is unsafe in-place under autocast; computing it outside the
    autocast context in fp32 is the supported pattern).
    """
    r = r.float()
    p = p.float()
    s = s.float()
    hit = hit.float()
    net_r = net_r.float()
    cost_r = cost_r.float()
    am = net_mask  # rows with defined net_r (costed & entry & exit close)
    bm = hit_mask  # rows with a defined hit (entry exists)

    # BCE (confidence) on p
    bce = F.binary_cross_entropy(p[bm], hit[bm].clamp(0, 1))

    # regression heads
    r_mse = F.mse_loss(r[am], net_r[am])
    resid = net_r[am] - r[am]
    sg = F.mse_loss(s[am].square(), resid.square())

    # decision hinge: EV_hat = p*b - (1-p) - cost_r = p*(b+1) - 1 - cost_r
    if am.any():
        ev_hat = p[am] * b - (1 - p[am]) - cost_r[am]
        ev_hinge = F.relu(0.0 - ev_hat).mean()
    else:
        ev_hinge = torch.zeros((), device=r.device)

    # soft ECE on p (all rows with an entry)
    ece = soft_ece(p[bm], hit[bm], n_bins=cfg.ece_n_bins, tau=cfg.ece_tau)

    total = (cfg.lambda_ev * ev_hinge + cfg.lambda_bce * bce
             + cfg.lambda_r * r_mse + cfg.lambda_sig * sg
             + cfg.lambda_ece * ece)
    return {"bce": bce, "r": r_mse, "sig": sg, "ev": ev_hinge, "ece": ece,
            "total": total}


def soft_ece(p: torch.Tensor, hit: torch.Tensor, *, n_bins: int,
             tau: float) -> torch.Tensor:
    """Differentiable ECE via Gaussian kernel bin weights."""
    if p.numel() == 0:
        return torch.zeros((), device=p.device)
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=p.device)
    centers = (edges[:-1] + edges[1:]) / 2.0
    w = torch.exp(-((p[:, None] - centers[None, :]) ** 2) / (tau * tau))
    wsum = w.sum(dim=0).clamp(min=1e-6)               # (bins,)
    p_b = (w * p[:, None]).sum(dim=0) / wsum
    h_b = (w * hit[:, None]).sum(dim=0) / wsum
    w_b = wsum / wsum.sum()
    return (w_b * (p_b - h_b).abs()).sum()


# ---------------------------------------------------------------------------
# Fold training
# ---------------------------------------------------------------------------
@dataclass
class FoldTensors:
    tab: torch.Tensor       # (n, 2*n_tab) float32
    day: torch.Tensor       # (n, Ld) float32
    dmask: torch.Tensor
    eve: torch.Tensor
    emask: torch.Tensor
    group_ids: torch.Tensor  # int64
    hit: torch.Tensor
    net_r: torch.Tensor
    hit_mask: torch.Tensor
    net_mask: torch.Tensor
    cost_r: torch.Tensor


def build_fold_tensors(prep: PrepData, idx: np.ndarray, b: float,
                       exit_variant: str, tab_norm: np.ndarray,
                       device: str) -> FoldTensors:
    frame = prep.frame
    hit, net_r, hit_mask, net_mask = config_targets(
        frame, b, exit_variant)
    d_ex = frame["d_ex_ord"].to_numpy(dtype=np.int64)
    # group ids: rank of each distinct d_ex within this fold's rows
    uniq = np.unique(d_ex[idx])
    mapping = {int(u): i for i, u in enumerate(uniq)}
    group_ids = np.array([mapping[int(d_ex[i])] for i in idx], dtype=np.int64)
    return FoldTensors(
        tab=torch.as_tensor(tab_norm,
                            dtype=torch.float32).to(device),
        day=torch.as_tensor(prep.day[idx],
                            dtype=torch.float32).to(device),
        dmask=torch.as_tensor(prep.dmask[idx],
                              dtype=torch.float32).to(device),
        eve=torch.as_tensor(prep.eve[idx],
                            dtype=torch.float32).to(device),
        emask=torch.as_tensor(prep.emask[idx],
                              dtype=torch.float32).to(device),
        group_ids=torch.as_tensor(group_ids, dtype=torch.int64).to(device),
        hit=torch.as_tensor(hit[idx], dtype=torch.float32).to(device),
        net_r=torch.as_tensor(net_r[idx], dtype=torch.float32).to(device),
        hit_mask=torch.as_tensor(hit_mask[idx]).to(device),
        net_mask=torch.as_tensor(net_mask[idx]).to(device),
        cost_r=torch.as_tensor(
            frame["cost_R"].to_numpy(dtype=np.float64)[idx],
            dtype=torch.float32).to(device),
    )


def fit_fold(xtr: FoldTensors, xva: FoldTensors, *, cfg: NetConfig,
             tcfg: TrainConfig, b: float, seed: int, device: str,
             n_tab: int, path_day_len: int, path_eve_len: int) -> EventEvNet:
    """Train one fold model with early stopping on the fold's val window."""
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = EventEvNet(n_tab, cfg, path_day_len, path_eve_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr,
                            weight_decay=tcfg.weight_decay)
    best_state: dict[str, Any] | None = None
    best_val = float("inf")
    patience = 0
    for _ in range(tcfg.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(device):
            r, p, s = model(xtr.tab, xtr.day, xtr.dmask, xtr.eve, xtr.emask,
                            xtr.group_ids)
        # Loss OUTSIDE autocast: binary_cross_entropy is "unsafe to autocast"
        # (torch policy); computing it without the autocast policy is correct
        # and matches "autocast covers matmuls/norms, loss in fp32/bf16 math".
        loss = event_ev_loss(r, p, s, xtr.hit, xtr.net_r, xtr.hit_mask,
                             xtr.net_mask, xtr.cost_r, b, tcfg)["total"]
        loss.backward()
        opt.step()
        # early-stop on the fold's own validation window (pre-reg)
        model.eval()
        with torch.no_grad():
            with autocast_ctx(device):
                r, p, s = model(xva.tab, xva.day, xva.dmask, xva.eve,
                                xva.emask, xva.group_ids)
            vd = event_ev_loss(r, p, s, xva.hit, xva.net_r, xva.hit_mask,
                               xva.net_mask, xva.cost_r, b, tcfg)
        vtot = float(vd["total"].detach().cpu())
        if vtot < best_val:
            best_val = vtot
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= tcfg.early_stop_patience:
                break
    if best_state is None:
        raise RuntimeError("early-stopping never improved")
    model.load_state_dict(best_state)
    return model


def predict_fold(model: EventEvNet, x: FoldTensors, device: str,
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad(), autocast_ctx(device):
        r, p, s = model(x.tab, x.day, x.dmask, x.eve, x.emask, x.group_ids)
    # heads are bf16 under autocast; numpy has no bf16 -> cast to fp32
    return (r.float().detach().cpu().numpy(), p.float().detach().cpu().numpy(),
            s.float().detach().cpu().numpy())


# ---------------------------------------------------------------------------
# OOF + ensemble
# ---------------------------------------------------------------------------
def oof_predict_seed(prep: PrepData, cfg: EventEvModelConfig, *,
                     b: float, exit_variant: str, seed: int,
                     device: str) -> pd.DataFrame:
    """Per-seed OOF predictions (concatenated over folds 1..K-1)."""
    frames: list[pd.DataFrame] = []
    folds = purged_cpcv_folds(prep, n_folds=cfg.cv.n_folds,
                              purge_days=cfg.cv.purge_days)
    for train_idx, val_idx in folds:
        tab_t, tab_v = normalize_fold_tab(prep, train_idx, val_idx)
        xtr = build_fold_tensors(prep, train_idx, b, exit_variant, tab_t,
                                 device)
        xva = build_fold_tensors(prep, val_idx, b, exit_variant, tab_v,
                                 device)
        model = fit_fold(xtr, xva, cfg=cfg.net, tcfg=cfg.train, b=b,
                         seed=seed, device=device, n_tab=len(TABULAR_FEATURES),
                         path_day_len=cfg.path_day_len,
                         path_eve_len=cfg.path_eve_len)
        r, p, s = predict_fold(model, xva, device)
        sub = prep.frame.iloc[val_idx].copy()
        sub = sub.reset_index(drop=True)
        sub["p_hat"] = p
        sub["r_hat"] = r
        sub["sigma_hat"] = s
        frames.append(sub)
    if not frames:
        raise RuntimeError("no OOF folds")
    return pd.concat(frames, ignore_index=True)


def oof_ensemble(prep: PrepData, cfg: EventEvModelConfig, *, b: float,
                 exit_variant: str, device: str) -> pd.DataFrame:
    """Mean over the fixed seed set -> one OOF prediction frame per config."""
    acc: list[pd.DataFrame] = []
    for seed in cfg.seeds:
        acc.append(oof_predict_seed(prep, cfg, b=b, exit_variant=exit_variant,
                                    seed=seed, device=device))
    base = acc[0]
    key = ["secid", "d_lb", "d_ex", "seg"]
    ens = base[key].copy()
    p_hat = np.mean([d["p_hat"].to_numpy() for d in acc], axis=0)
    r_hat = np.mean([d["r_hat"].to_numpy() for d in acc], axis=0)
    sig2 = np.mean([d["sigma_hat"].to_numpy() ** 2 for d in acc], axis=0)
    ens["p_hat"] = p_hat
    ens["r_hat"] = r_hat
    ens["sigma_hat"] = np.sqrt(sig2)
    for c in ("d_ex_ord", "cost_R", "seg"):
        ens[c] = base[c].to_numpy()
    rcol = f"r_mult_b{b}_{exit_variant}"
    hitcol = f"hit_b{b}"
    ens["net_r"] = (base[rcol].to_numpy()
                    - base["cost_R"].to_numpy())
    ens["hit"] = base[hitcol].to_numpy()
    ens["ok"] = (~np.isnan(ens["net_r"].to_numpy())).astype(bool)
    ens["rcol"] = rcol
    return ens


# ---------------------------------------------------------------------------
# Decision / portfolio / metrics
# ---------------------------------------------------------------------------
def select_portfolio(ens: pd.DataFrame, *, b: float, cap_per_day: int = 3,
                     rate_per_month: float = 10.0) -> pd.DataFrame:
    """EV-based portfolio on an OOF ensemble frame.

    Decision ``EV_hat = p*(b+1) - 1 - cost_R > 0``; rank ``EV_hat/sigma``;
    local caps (1 per (d_ex, secid), ``cap_per_day`` per d_ex) then the global
    rate cap ``round(rate_per_month/21 * n_days)``.
    """
    d = ens[ens["ok"]].copy()
    p = d["p_hat"].to_numpy(dtype=np.float64)
    c = d["cost_R"].to_numpy(dtype=np.float64)
    s = d["sigma_hat"].to_numpy(dtype=np.float64)
    ev = p * (b + 1.0) - 1.0 - c
    # Rank EV_hat/sigma_hat when sigma_hat present (net ensembles); fall back to
    # EV_hat when sigma is NaN/<=0 (baseline has no variance head -> same rule,
    # without the variance modifier; never degenerates to frame row order).
    ratio = np.divide(ev, s, out=np.full_like(ev, np.nan), where=s > 0)
    score = np.where(np.isfinite(ratio), ratio, ev)
    d["EV_hat"] = ev
    d["score"] = score
    d = d[d["EV_hat"] > 0].copy()
    if len(d) == 0:
        return d.iloc[0:0].copy()
    d = d.sort_values("score", ascending=False)
    d = d.drop_duplicates(subset=["d_ex", "secid"], keep="first")
    d = d.groupby("d_ex", sort=False).head(cap_per_day)
    n_days = int(ens["d_ex"].nunique())
    cap_total = max(1, round(rate_per_month / 21.0 * n_days))
    d = d.sort_values("score", ascending=False).head(cap_total)
    return d


def day_block_boot_lb(net_r: np.ndarray, days: np.ndarray, *, b_boot: int,
                      seed: int, q: float = 0.05) -> tuple[float, float]:
    """Day-block bootstrap on net_r grouped by day -> (mean, LB)."""
    uniq = np.unique(days)
    u = np.array([net_r[days == day].mean() for day in uniq])
    rng = np.random.default_rng(seed)
    means = np.empty(b_boot, dtype=np.float64)
    for i in range(b_boot):
        idx = rng.integers(0, len(uniq), size=len(uniq))
        means[i] = u[idx].mean()
    lb = float(np.percentile(means, 100 * q))
    return float(u.mean()), lb


def portfolio_metrics(sel: pd.DataFrame, *, b: float,
                      gate: GateConfig) -> dict[str, Any]:
    """Gate metrics of a selected portfolio."""
    n = int(len(sel))
    if n == 0:
        return {"n": 0, "hit": None, "ev": None, "ece": None, "ci_lb": None,
                "ci_mean": None, "verdict": False}
    hit = float(np.nanmean(sel["hit"].to_numpy(dtype=np.float64)))
    net_r = sel["net_r"].to_numpy(dtype=np.float64)
    ev = float(np.nanmean(net_r))
    p = sel["p_hat"].to_numpy(dtype=np.float64)
    y = sel["hit"].to_numpy(dtype=np.float64)
    ece = _hard_ece(p, y, n_bins=gate.ece_n_bins)
    days = sel["d_ex_ord"].to_numpy(dtype=np.int64)
    ci_mean, ci_lb = day_block_boot_lb(net_r, days, b_boot=gate.ci_boot_b,
                                       seed=gate.ci_seed)
    return {"n": n, "hit": round(hit, 4), "ev": round(ev, 4),
            "ece": round(ece, 4), "ci_lb": round(ci_lb, 4),
            "ci_mean": round(ci_mean, 4)}


def _hard_ece(p: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    """Post-hoc ECE over the SELECTED rows (standard definition).

    Compares each bin's mean ``p_hat`` to the **bin-local** mean of the hit
    labels ``y`` (not a scalar global hit). (The training ECE is the soft one.)
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    tot = 0.0
    n = len(p)
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1])
        if i == n_bins - 1:
            mask |= (p == 1.0)
        nb = int(mask.sum())
        if nb == 0:
            continue
        tot += nb / n * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(tot)


def placebo_q99_hit(sel: pd.DataFrame, *, hitcol: str = "hit",
                    n_perm: int, seed: int) -> dict[str, float]:
    """Within-day permutation of the hit label on the FIXED selection.

    Returns ``{"real_hit", "q99", "null_mean", "p"}`` where ``p`` is the
    fraction of permutations with hit >= real.
    """
    days = sel["d_ex"].to_numpy()
    hit = sel[hitcol].to_numpy(dtype=np.float64)
    uniq = np.unique(days)
    by_day = {u: np.where(days == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    real = float(np.nanmean(hit))
    nulls = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = hit.copy()
        for idx in by_day.values():
            if len(idx) > 1:
                perm[idx] = rng.permutation(perm[idx])
        nulls[i] = float(np.nanmean(perm))
    q99 = float(np.percentile(nulls, 99.0))
    p_ge = float(np.mean(nulls >= real))
    return {"real_hit": round(real, 4), "q99": round(q99, 4),
            "null_mean": round(float(nulls.mean()), 4), "p": round(p_ge, 4)}


def blind_ev_same_engine(ens: pd.DataFrame) -> float:
    """Apples-to-apples blind: mean net_r of ALL OOF ok rows (same engine)."""
    ok = ens["ok"].to_numpy(dtype=bool)
    return float(np.nanmean(ens["net_r"].to_numpy(dtype=np.float64)[ok]))


def blind_stats_same_engine(ens: pd.DataFrame) -> dict[str, float]:
    """Blind (ev, hit) of ALL OOF ok rows on the SAME 1m-touch engine."""
    ok = ens["ok"].to_numpy(dtype=bool)
    net = ens["net_r"].to_numpy(dtype=np.float64)[ok]
    hits = ens["hit"].to_numpy(dtype=np.float64)[ok]
    return {"ev": float(np.nanmean(net)), "hit": float(np.nanmean(hits))}


def gate_verdict(m: dict[str, Any], blind_ev: float, gate: GateConfig,
                 placebo: dict[str, float] | None,
                 ) -> dict[str, Any]:
    """One deterministic gate evaluation (pre-reg bits)."""
    bits = {
        "hit": bool(m["hit"] is not None and m["hit"] >= gate.hit_min),
        "ev": bool(m["ev"] is not None and m["ev"] >= gate.ev_min),
        "n": bool(m["n"] >= gate.n_min),
        "ece": bool(m["ece"] is not None and m["ece"] <= gate.ece_max),
        "ci_lb": bool(m["ci_lb"] is not None and m["ci_lb"] > gate.ci_lb_low),
        "delta_blind": bool(
            m["ev"] is not None and (m["ev"] - blind_ev) >= gate.delta_blind_low),
    }
    if placebo is not None:
        bits["placebo"] = bool(placebo["real_hit"] >= placebo["q99"])
    else:
        bits["placebo"] = False
    return {
        "bits": bits,
        "verdict": bool(all(bits.values())),
        "delta_blind": None if m["ev"] is None else round(
            float(m["ev"]) - blind_ev, 4),
        "blind_ev": round(blind_ev, 4),
        # render all 20 seeds' EV for the report
    }


def run_config(prep: PrepData, cfg: EventEvModelConfig, *, b: float,
               exit_variant: str) -> dict[str, Any]:
    """Full OOF pipeline for one (b, exit) config -> report block."""
    device = resolve_device(cfg.device)
    enable_determinism()
    ens = oof_ensemble(prep, cfg, b=b, exit_variant=exit_variant,
                       device=device)
    blind = blind_ev_same_engine(ens)
    blind_hit = blind_stats_same_engine(ens)["hit"]
    sel = select_portfolio(ens, b=b, cap_per_day=cfg.cap_per_day,
                           rate_per_month=cfg.rate_per_month)
    m = portfolio_metrics(sel, b=b, gate=cfg.gate)
    pl = None
    if len(sel):
        pl = placebo_q99_hit(sel, n_perm=cfg.gate.placebo_perm,
                             seed=cfg.gate.ci_seed)
    gv = gate_verdict(m, blind, cfg.gate, pl)
    return {
        "b": b, "exit_variant": exit_variant,
        "n_oof": int(len(ens)),
        "n_oof_ok": int(ens["ok"].sum()),
        "blind_ev": round(blind, 4),
        "blind_hit": round(blind_hit, 4),
        "portfolio": {"n_selected": int(len(sel)),
                      "rate_per_month": round(
                          len(sel) / max(1.0, ens["d_ex"].nunique()) * 21, 2)},
        "metrics": m,
        "placebo": pl,
        "gate": gv,
        "sel_preview": (sel[["secid", "d_lb", "d_ex", "p_hat", "EV_hat",
                             "score", "hit", "net_r"]]
                        .head(5).to_dict(orient="records")),
    }


def lgbm_oof_predict(prep: PrepData, cfg: EventEvModelConfig, *, b: float,
                     exit_variant: str, seed: int) -> pd.DataFrame:
    """LightGBM baseline: BCE on tabular features, same CPCV folds.

    Returns the same OOF frame shape as ``oof_predict_seed``.
    """
    import lightgbm as lgb

    frame = prep.frame
    hit, _net_r, hit_mask, net_mask = config_targets(frame, b, exit_variant)
    frames: list[pd.DataFrame] = []
    folds = purged_cpcv_folds(prep, n_folds=cfg.cv.n_folds,
                              purge_days=cfg.cv.purge_days)
    for train_idx, val_idx in folds:
        xt = frame[list(TABULAR_FEATURES)].to_numpy(dtype=np.float64)[train_idx]
        xv = frame[list(TABULAR_FEATURES)].to_numpy(dtype=np.float64)[val_idx]
        yt = hit[train_idx]
        tm = hit_mask[train_idx]
        if int(tm.sum()) == 0:
            raise RuntimeError("LGBM: no labelled train rows in fold")
        dtr = lgb.Dataset(xt[tm], label=yt[tm].astype(np.int32))
        par = {
            "objective": "binary",
            "verbosity": -1,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 4,
            "learning_rate": 0.05,
            "num_leaves": 7,
            "min_data_in_leaf": 8,
            "n_estimators": 300,
            "bagging_freq": 0,
        }
        m = lgb.train(par, dtr, num_boost_round=200)
        pv = m.predict(xv, num_iteration=m.best_iteration
                       if hasattr(m, "best_iteration") else None)
        sub = frame.iloc[val_idx].copy().reset_index(drop=True)
        sub["p_hat"] = pv
        sub["r_hat"] = np.nan
        sub["sigma_hat"] = np.nan
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def lgbm_ensemble(prep: PrepData, cfg: EventEvModelConfig, *, b: float,
                  exit_variant: str) -> pd.DataFrame:
    acc = [lgbm_oof_predict(prep, cfg, b=b, exit_variant=exit_variant,
                            seed=s) for s in cfg.seeds]
    base = acc[0]
    ens = base[["secid", "d_lb", "d_ex", "seg"]].copy()
    ens["p_hat"] = np.mean([d["p_hat"].to_numpy() for d in acc], axis=0)
    for c in ("d_ex_ord", "cost_R"):
        ens[c] = base[c].to_numpy()
    # Baseline has no variance head: r_hat/sigma_hat are NaN.  select_portfolio
    # then falls back to ranking by EV_hat alone (same decision rule, without
    # the variance modifier) - never a KeyError and never row-order.
    ens["r_hat"] = np.nan
    ens["sigma_hat"] = np.nan
    rcol = f"r_mult_b{b}_{exit_variant}"
    ens["net_r"] = base[rcol].to_numpy() - base["cost_R"].to_numpy()
    ens["hit"] = base[f"hit_b{b}"].to_numpy()
    ens["ok"] = (~np.isnan(ens["net_r"].to_numpy())).astype(bool)
    return ens


def run_lgbm_baseline(prep: PrepData, cfg: EventEvModelConfig, *, b: float,
                      exit_variant: str) -> dict[str, Any]:
    ens = lgbm_ensemble(prep, cfg, b=b, exit_variant=exit_variant)
    blind = blind_ev_same_engine(ens)
    blind_hit = blind_stats_same_engine(ens)["hit"]
    sel = select_portfolio(ens, b=b, cap_per_day=cfg.cap_per_day,
                           rate_per_month=cfg.rate_per_month)
    m = portfolio_metrics(sel, b=b, gate=cfg.gate)
    gv = gate_verdict(m, blind, cfg.gate, None)
    return {"metrics": m, "blind_ev": round(blind, 4),
            "blind_hit": round(blind_hit, 4), "gate": gv}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_event_ev(cfg: EventEvModelConfig | None = None, *,
                 dataset_run: str | None = None) -> dict[str, Any]:
    cfg = cfg or EventEvModelConfig()
    if dataset_run:
        cfg = cfg.model_copy(update={"dataset_run": dataset_run})
    frame = load_event_frame(cfg.dataset_run)
    prep = build_prep(frame, cfg)

    configs: dict[str, dict[str, Any]] = {}
    for b in cfg.geometries:
        for v in cfg.exit_variants:
            key = f"b{b}_{v}"
            logger.info("LP-Event-Net config %s", key)
            configs[key] = run_config(prep, cfg, b=b, exit_variant=v)
            configs[key]["lgbm"] = run_lgbm_baseline(
                prep, cfg, b=b, exit_variant=v)

    # choose (b, exit) by OOF EV (pre-reg), render all 20 configs
    valid = [(k, c) for k, c in configs.items()
             if c["metrics"]["ev"] is not None]
    chosen = max(valid, key=lambda kv: kv[1]["metrics"]["ev"])[0]
    chosen_cfg = configs[chosen]

    kill = (chosen_cfg["metrics"]["ev"] is not None
            and chosen_cfg["metrics"]["ev"] < cfg.kill_ev_low)

    if kill:
        verdict_label = "KILL"
    elif bool(chosen_cfg["gate"]["verdict"]):
        verdict_label = "PASS"
    else:
        verdict_label = "FAIL"

    import time
    return {
        "model_version": MODEL_VERSION,
        "run_id": "RUN-" + time.strftime("%Y%m%d-%H%M%S") + "-ev2net",
        "dataset_run": cfg.dataset_run,
        "git_sha": _git_sha(),
        "kernel": _gpu_kernel(),
        "disable_lgbm": bool(os.environ.get("EVENT_EV_NO_LGBM")),
        "kill_ev_low": cfg.kill_ev_low,
        "configs": configs,
        "chosen": chosen,
        "chosen_gate": chosen_cfg["gate"],
        "chosen_metrics": chosen_cfg["metrics"],
        "chosen_placebo": chosen_cfg["placebo"],
        "kill_triggered": bool(kill),
        "verdict": bool(chosen_cfg["gate"]["verdict"]),
        "verdict_label": verdict_label,
    }


def _gpu_kernel() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda": cuda_available_torch()}
    if info["cuda"]:
        info["name"] = torch.cuda.get_device_name(0)
        info["capability"] = list(torch.cuda.get_device_capability(0))
        try:
            info["memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        except Exception:
            pass
        try:
            info["util"] = torch.cuda.utilization(0)
        except Exception:
            pass
    return info


def _git_sha() -> str:
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"],
                             capture_output=True, text=True, cwd=PROJECT_ROOT)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"
