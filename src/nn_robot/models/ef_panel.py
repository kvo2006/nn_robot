r"""E2 Stage A panel-pretrain + M2 flow-pretrain (PLAN-20261215k §2.2/§2.3/§5).

Primary artifact of the E2 wave (pre-reg T-20261215-45): *PanelSetEncoder* — a
set/self-attention encoder over the daily cross-section (names of a day) trained
on the **train-only** xsec panel (361 736 rows / 1 925 days, no test rows ever
enter the module), plus *M2FlowEncoder* — a small weak-supervision flow net
("поток → реверс") pretrained on M2 train events.

Design (PLAN §2.2, verbatim where possible):

* input per (name, day): 12 PIT panel features (ret_1/5/21, mkt-relative,
  range, vol20, log value/volume, log age, liquid20 flag) + secid embedding 16
  + day_ctx (8 PIT market-state stats broadcast over the day).
* 2 self-attention blocks over the **names of the day** (d=64, 4 heads,
  dropout 0.1, LayerNorm, MLP 64→256→64, residual).  Attention is strictly
  within-day (batch dim = day; keys don't cross days).
* heads: (i) per-day ListNet on rank-gauss(fwd_ret_5) (+ fwd_ret_21 multi-task,
  loss weight 0.5), (ii) masked-feature reconstruction on 15 % of
  (name, feature) entries (loss weight 0.5).  *Simplification note*: the PLAN
  proposes ISAB with learned inducing points; with ≤ ~250 names/day plain
  masked self-attention is equivalent in capacity, cheaper and deterministic —
  the "per-day softmax on rank-gauss" (ListNet top-1) is used verbatim, which
  the PLAN explicitly allows ("если ListNet per-day тяжёл — per-day softmax на
  rank-gauss"; it is the same top-1 ListNet objective).
* output: emb_panel[secid, day] (32) + day_ctx (8).  Training: AdamW lr 3e-4,
  wd 1e-2, 30 epochs, batch = 8 days (padded to the batch max names),
  AMP bf16 (loss fp32), ``torch.use_deterministic_algorithms(True)``,
  seeds {7,11,15,19,23}.  No early stopping (never on val).

Transfer readout (in the diag script, not this module): a **deterministic
linear readout** = ridge regression from [emb_panel 32, day_ctx 8] to
per-day rank-gauss(fwd_ret_5), fitted on panel train rows only (never on
events) — this is the "детерминированный линейный ридаут 32+8" of the task.
The M2 contribution adds the M2-flow representation as input features of the
same ridge (ablation Δ transfer SK).

Determinism: fixed seeds + deterministic algorithms + fixed data order →
repeat runs are byte-identical (verified by the smoke and by the E2 RERUN).
The module is pure torch/numpy: all I/O and heavy pandas live in
``scripts/diag/ef_e2_20261216.py``.

CUDA (RULES §6): training is CUDA-only — requesting a train with CUDA
unavailable is a hard RuntimeError (no silent CPU fallback).  Unit tests may
use small CPU inference-only paths.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# frozen schema / hyper-parameters
# ---------------------------------------------------------------------------
#: 12 PIT numeric features per (name, day) derived from the xsec panel.
PANEL_FEATURES: tuple[str, ...] = (
    "ret_1", "xret_1", "ret_5", "xret_5", "ret_21", "xret_21",
    "range", "vol20", "log_value", "log_volume", "log_age", "liquid20",
)
N_FEAT: int = len(PANEL_FEATURES)

#: 8 PIT market-state stats per day (broadcast over the day's names).
DAY_CTX_FEATURES: tuple[str, ...] = (
    "mkt_ret", "mkt_vol", "mkt_range", "mkt_log_value",
    "mkt_log_n", "mkt_ret_5", "mkt_ret_21", "mkt_vol20",
)
N_CTX: int = len(DAY_CTX_FEATURES)

#: M2 flow inputs (weak supervision): v_sig (sign-log), signed_share, pos,
#: ret/sigma20, log1p(sigma20) — the "flow → reversal" channel.
M2_FEATURES: tuple[str, ...] = ("v_sig_rl", "signed_share", "pos", "ret_vol", "sigma20_rl")
N_M2_FEAT: int = len(M2_FEATURES)

SEEDS: tuple[int, ...] = (7, 11, 15, 19, 23)
D_SECID: int = 16       # secid embedding width
D_MODEL: int = 64       # transformer width
N_HEADS: int = 4
N_BLOCKS: int = 2
D_EMB: int = 32         # emb_panel output width
DROPOUT: float = 0.1
RECON_FRAC: float = 0.15
LISTNET_LAM21: float = 0.5   # fwd_ret_21 multi-task weight
RECON_LAMBDA: float = 0.5
DEFAULT_LR: float = 3e-4
DEFAULT_WD: float = 1e-2
DEFAULT_EPOCHS: int = 30
BATCH_DAYS: int = 8
D_FC: int = 32          # M2 flow hidden width
D_FLOW: int = 16        # M2 flow representation width


@dataclass
class PanelConfig:
    seed: int = 7
    epochs: int = DEFAULT_EPOCHS
    lr: float = DEFAULT_LR
    wd: float = DEFAULT_WD
    n_blocks: int = N_BLOCKS
    d_model: int = D_MODEL
    d_secid: int = D_SECID
    d_emb: int = D_EMB
    n_heads: int = N_HEADS
    dropout: float = DROPOUT
    recon_frac: float = RECON_FRAC
    lam21: float = LISTNET_LAM21
    recon_lambda: float = RECON_LAMBDA
    batch_days: int = BATCH_DAYS
    grad_clip: float = 1.0
    n_feat: int = N_FEAT
    n_ctx: int = N_CTX
    device: str = ""      # "" -> auto (cuda|cpu); "cuda" override (fail-fast if absent)
    amp: bool = True      # bf16 autocast only used on CUDA


@dataclass
class M2Config:
    seed: int = 7
    epochs: int = 12
    lr: float = 1e-3
    wd: float = 1e-4
    d_hidden: int = D_FC
    d_flow: int = D_FLOW
    dropout: float = 0.1
    batch: int = 512
    d_in: int = N_M2_FEAT
    device: str = ""
    amp: bool = True


# ---------------------------------------------------------------------------
# CUDA / determinism helpers (mirror sf_net / event_ev, restore-on-exit)
# ---------------------------------------------------------------------------
def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:  # noqa: BLE001
        return False


def resolve_device(requested: str = "") -> str:
    d = str(requested).strip().lower()
    if not d:
        return "cuda" if cuda_available() else "cpu"
    if d.startswith("cuda") and not cuda_available():
        raise RuntimeError(
            "ef_panel: device 'cuda' requested but CUDA unavailable "
            "(RULES 6 -- no silent CPU fallback)")
    return d


def _deterministic_enabled() -> bool:
    for name in ("are_deterministic_algorithms_enabled",
                 "is_deterministic_algorithms_enabled"):
        fn = getattr(torch, name, None)
        if fn is not None:
            try:
                return bool(fn())
            except Exception:  # noqa: BLE001
                return False
    return False


def enable_determinism() -> tuple[bool, bool, bool]:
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


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
class _AttnBlock(nn.Module):
    """Masked self-attention over the names of a day (batch dim = day).

    Q/K/V are linear projections of the same representation; attention is
    strictly within-day (nothing crosses the batch/day axis).  Padding rows
    are masked (diagonal self-attend fallback keeps them finite; their output
    is zeroed and never used by the losses).
    """

    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.do = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * d, d),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        key_valid = mask[:, None, :, None]                               # (B,1,N,1)
        diag = torch.eye(N, device=x.device, dtype=torch.bool)[None, None]  # (1,1,N,N)
        bias = torch.where(key_valid | diag, 0.0, float("-inf"))          # (B,1,N,N)
        attn = F.softmax((q @ k.transpose(-1, -2)) * (self.dh ** -0.5) + bias, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, self.d)
        x = x + self.do(self.proj(out))
        x = x + self.mlp(self.ln2(x))
        return x


class PanelSetEncoder(nn.Module):
    """Stage A encoder of the daily cross-section (PLAN §2.2)."""

    def __init__(self, n_secids: int, cfg: PanelConfig):
        super().__init__()
        self.cfg = cfg
        # +1 bucket: out-of-set / unseen secids map to index n_secids (zeros-ish
        # shared representation); never trained to a specific name.
        self.secid_emb = nn.Embedding(n_secids + 1, cfg.d_secid)
        self.name_proj = nn.Linear(cfg.n_feat + cfg.d_secid + cfg.n_ctx, cfg.d_model)
        self.blocks = nn.ModuleList(
            [_AttnBlock(cfg.d_model, cfg.n_heads, cfg.dropout)
             for _ in range(cfg.n_blocks)])
        self.emb_linear = nn.Linear(cfg.d_model, cfg.d_emb)
        self.head5 = nn.Linear(cfg.d_model, 1)     # per-day ListNet, fwd_ret_5
        self.head21 = nn.Linear(cfg.d_model, 1)    # per-day ListNet, fwd_ret_21
        self.recon_head = nn.Linear(cfg.d_model, cfg.n_feat)

    def forward(
        self,
        feat: torch.Tensor,          # (B, N, F)  float32, already masked for recon
        secid: torch.Tensor,         # (B, N)     int64 (in [0, n_secids])
        day_ctx: torch.Tensor,       # (B, C)     float32
        mask: torch.Tensor,          # (B, N)     bool (valid names)
    ) -> dict[str, torch.Tensor]:
        B, N, _ = feat.shape
        C = day_ctx.shape[-1]
        x = torch.cat([feat, self.secid_emb(secid),
                       day_ctx[:, None, :].expand(B, N, C)], dim=-1)
        x = self.name_proj(x)
        for blk in self.blocks:
            x = blk(x, mask)
        h = x * mask[:, :, None].float()            # zero padding rows
        msk = mask[:, :, None].float()              # (B, N, 1)
        emb = self.emb_linear(h) * msk              # padding -> exact zero (no bias leak)
        return {
            "h": h,
            "emb": emb,                                    # (B, N, 32)
            "ctx": day_ctx,                                # (B, 8)
            "score5": self.head5(h).squeeze(-1) * msk.squeeze(-1),   # (B, N)
            "score21": self.head21(h).squeeze(-1) * msk.squeeze(-1),
            "recon": self.recon_head(h) * msk,             # (B, N, F)
        }


class M2FlowEncoder(nn.Module):
    """Small weak-supervision flow net on M2 (поток → реверс).

    MLP over robust M2 flow features -> 16-dim representation + a head that
    predicts the bounded direction-strength ``tanh(R / 2)`` of the M2 event.
    The representation (not the head) is what later feeds the event readout.
    """

    def __init__(self, cfg: M2Config):
        super().__init__()
        self.cfg = cfg
        self.net = nn.Sequential(
            nn.Linear(cfg.d_in, cfg.d_hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_hidden, cfg.d_hidden), nn.GELU(),
            nn.Linear(cfg.d_hidden, cfg.d_flow),
        )
        self.head = nn.Linear(cfg.d_flow, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        rep = self.net(x)
        return {"rep": rep, "logit": self.head(rep).squeeze(-1)}


# ---------------------------------------------------------------------------
# losses ($2.4, Stage A)
# ---------------------------------------------------------------------------
def _masked_log_softmax(score: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """log_softmax over the valid entries of each row (padding -> -inf→p=0)."""
    s = score.masked_fill(~valid, float("-inf"))
    return F.log_softmax(s, dim=-1)


def listnet_loss(score: torch.Tensor, target: torch.Tensor,
                 valid: torch.Tensor) -> torch.Tensor:
    """Per-day ListNet (top-1) cross-entropy over row-valid items, mean over days.

    ``target``: rank-gauss(fwd_ret_h) within the day (NaN rows excluded via
    ``valid``).  The predicted score is masked to the valid items, the target
    is softmaxed over the valid items.  Rows with **no** valid item (a fully
    NaN-target day) contribute zero loss (softmax of an all -inf row is NaN,
    so it is replaced by 0 before averaging).
    """
    has_valid = valid.any(dim=-1)                              # (B,)
    logp = _masked_log_softmax(score, valid)                   # (B, N)
    t = target.masked_fill(~valid, float("-inf"))
    p = F.softmax(t, dim=-1) * valid.float()                   # (B, N)
    rowsum = (p * logp).sum(dim=-1)                            # (B,)
    rowsum = torch.where(has_valid, rowsum, torch.zeros_like(rowsum))
    n_valid = has_valid.float().sum().clamp(min=1.0)
    return -(rowsum * has_valid.float()).sum() / n_valid


def recon_loss(recon: torch.Tensor, feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE on the masked (name, feature) entries only."""
    m = mask.float()                                         # (B, N, F) 0/1
    n = float(m.sum())
    if n <= 0:
        return torch.zeros((), device=recon.device)
    return ((recon - feat).square() * m).sum() / n


# ---------------------------------------------------------------------------
# data prep: per-day tensors (deterministic, no lookahead)
# ---------------------------------------------------------------------------
def rank_gauss(day_values: np.ndarray) -> np.ndarray:
    """Per-day percentile rank -> inverse-normal (NaN preserved).

    Deterministic; used for the ListNet targets of the panel.
    """
    from scipy.stats import norm
    v = np.asarray(day_values, dtype=float)
    out = np.full(len(v), np.nan)
    finite = np.isfinite(v)
    if not finite.any():
        return out
    ranks = v[finite].argsort().argsort()
    p = (ranks + 1) / (finite.sum() + 1)
    out[finite] = norm.ppf(p)
    return out


def encode_m2_features(df: pd.DataFrame) -> np.ndarray:
    """Robust M2 flow inputs ``(n, N_M2_FEAT)`` in the fixed M2_FEATURES order.

    ``v_sig`` has huge outliers (up to ~1e9) -> sign-log before standardization
    is applied by the script; ``ret`` is divided by ``sigma20`` first.
    """
    v = df["v_sig"].to_numpy(float)
    v_sig_rl = np.sign(v) * np.log1p(np.abs(v))
    sigma = df["sigma20"].to_numpy(float)
    ret_vol = df["ret"].to_numpy(float) / (sigma + 1e-9)
    sigma20_rl = np.log1p(np.maximum(sigma, 0.0))
    cols = {
        "v_sig_rl": v_sig_rl,
        "signed_share": df["signed_share"].to_numpy(float),
        "pos": df["pos"].to_numpy(float),
        "ret_vol": ret_vol,
        "sigma20_rl": sigma20_rl,
    }
    return np.column_stack([cols[c] for c in M2_FEATURES]).astype(np.float64)


def m2_direction_target(df: pd.DataFrame) -> np.ndarray:
    """Bounded direction-strength label ``tanh(R / 2)`` (поток → реверс)."""
    R = df["R"].to_numpy(float)
    return np.tanh(R / 2.0).astype(np.float64)


# ---------------------------------------------------------------------------
# training (CUDA-only, deterministic)
# ---------------------------------------------------------------------------
def _autocast(amp: bool, device: str) -> torch.autocast:
    if amp and device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def train_panel_encoder(
    days: list[dict],
    n_secids: int,
    cfg: PanelConfig,
) -> PanelSetEncoder:
    """Train one PanelSetEncoder on per-day dicts.

    Each day dict: ``feat (Nd, F) float32``, ``secid (Nd,) int64``,
    ``day_ctx (C,) float32``, ``t5 (Nd,) float32``, ``v5 (Nd,) bool``,
    ``t21``/``v21``.  Days are sorted by date in the script; here they are
    consumed in the given (fixed) order — no shuffling (RULES/protocol).
    """
    device = resolve_device(cfg.device)
    if not device.startswith("cuda"):
        # CPU allowed ONLY for cfg.device explicitly "cpu" (used by tiny tests);
        # a bare auto-resolve CPU would be a silent fallback -> fail fast.
        if cfg.device != "cpu":
            raise RuntimeError(
                "ef_panel: CUDA required but unavailable (RULES 6); "
                "set device='cpu' only for tiny in-memory tests")
    prev = enable_determinism()
    try:
        torch.manual_seed(cfg.seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(cfg.seed)
        model = PanelSetEncoder(n_secids, cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
        n_days = len(days)
        bsz = cfg.batch_days
        for ep in range(cfg.epochs):
            model.train()
            total, nb = 0.0, 0
            for b0 in range(0, n_days, bsz):
                batch = days[b0:b0 + bsz]
                Bpb = len(batch)
                Nm = max(len(dd["feat"]) for dd in batch)
                feat = torch.zeros(Bpb, Nm, cfg.n_feat, device=device, dtype=torch.float32)
                secid = torch.zeros(Bpb, Nm, dtype=torch.long, device=device)
                cotx = torch.zeros(Bpb, cfg.n_ctx, device=device, dtype=torch.float32)
                mask = torch.zeros(Bpb, Nm, dtype=torch.bool, device=device)
                t5 = torch.full((Bpb, Nm), float("-inf"), device=device)
                v5 = torch.zeros(Bpb, Nm, dtype=torch.bool, device=device)
                t21 = torch.full((Bpb, Nm), float("-inf"), device=device)
                v21 = torch.zeros(Bpb, Nm, dtype=torch.bool, device=device)
                tgt_feat = torch.zeros(Bpb, Nm, cfg.n_feat, device=device, dtype=torch.float32)
                for j, dd in enumerate(batch):
                    n = len(dd["feat"])
                    feat[j, :n] = torch.as_tensor(dd["feat"], device=device)
                    secid[j, :n] = torch.as_tensor(dd["secid"], device=device)
                    cotx[j] = torch.as_tensor(dd["day_ctx"], device=device)
                    mask[j, :n] = True
                    t5[j, :n] = torch.as_tensor(dd["t5"], device=device)
                    v5[j, :n] = torch.as_tensor(dd["v5"], device=device)
                    t21[j, :n] = torch.as_tensor(dd["t21"], device=device)
                    v21[j, :n] = torch.as_tensor(dd["v21"], device=device)
                    tgt_feat[j, :n] = torch.as_tensor(dd["feat"], device=device)
                # masked-feature reconstruction: mask RECON_FRAC of valid entries
                rmask = (torch.rand(Bpb, Nm, cfg.n_feat, device=device)
                         < cfg.recon_frac) & mask[:, :, None]
                in_feat = feat.masked_fill(rmask, 0.0)
                opt.zero_grad(set_to_none=True)
                with _autocast(cfg.amp, device):
                    out = model(in_feat, secid, cotx, mask)
                # fp32 loss outside autocast; targets already fp32 on device
                l5 = listnet_loss(out["score5"].float(), t5, v5)
                l21 = listnet_loss(out["score21"].float(), t21, v21)
                lr_ = recon_loss(out["recon"].float(), tgt_feat, rmask)
                loss = l5 + cfg.lam21 * l21 + cfg.recon_lambda * lr_
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                total += float(loss.detach())
                nb += 1
            # per-epoch scalar (fp32, on CPU) — not used for early stopping
            model.eval()
        model.eval()
        return model
    finally:
        restore_determinism(prev)


def train_m2_encoder(
    X: np.ndarray, y: np.ndarray, cfg: M2Config,
) -> M2FlowEncoder:
    """Train M2FlowEncoder (CUDA-only; CPU allowed for tiny tests)."""
    device = resolve_device(cfg.device)
    if not device.startswith("cuda") and cfg.device != "cpu":
        raise RuntimeError(
            "ef_panel: CUDA required but unavailable (RULES 6); "
            "set device='cpu' only for tiny in-memory tests")
    prev = enable_determinism()
    try:
        torch.manual_seed(cfg.seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(cfg.seed)
        model = M2FlowEncoder(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
        Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
        yt = torch.as_tensor(y, dtype=torch.float32, device=device)
        n = len(Xt)
        order = np.arange(n)
        rng = np.random.RandomState(cfg.seed)
        rng.shuffle(order)
        bt = cfg.batch
        for ep in range(cfg.epochs):
            model.train()
            for b0 in range(0, n, bt):
                idx = torch.as_tensor(order[b0:b0 + bt], dtype=torch.long, device=device)
                xb, yb = Xt[idx], yt[idx]
                opt.zero_grad(set_to_none=True)
                with _autocast(cfg.amp, device):
                    out = model(xb)
                loss = F.mse_loss(out["logit"].float(), yb)
                loss.backward()
                opt.step()
        model.eval()
        return model
    finally:
        restore_determinism(prev)


def encode_panel_days(
    model: PanelSetEncoder,
    days: list[dict],
    device: str = "",
) -> list[np.ndarray]:
    """Deterministic eval-mode embeddings for per-day dicts (see train).

    Returns a list aligned with ``days``: each ``(Nd, D_EMB)`` float32 array
    (rows in the day's original order).  Pure inference, no RNG.
    """
    device = resolve_device(device) if not device else device
    model.to(device)
    model.eval()
    out: list[np.ndarray] = []
    bsz = 8
    with torch.no_grad():
        for b0 in range(0, len(days), bsz):
            batch = days[b0:b0 + bsz]
            Bpb = len(batch)
            Nm = max(len(dd["feat"]) for dd in batch)
            feat = torch.zeros(Bpb, Nm, model.cfg.n_feat, device=device, dtype=torch.float32)
            secid = torch.zeros(Bpb, Nm, dtype=torch.long, device=device)
            cotx = torch.zeros(Bpb, model.cfg.n_ctx, device=device, dtype=torch.float32)
            mask = torch.zeros(Bpb, Nm, dtype=torch.bool, device=device)
            offs = []
            for j, dd in enumerate(batch):
                n = len(dd["feat"])
                feat[j, :n] = torch.as_tensor(dd["feat"], device=device)
                secid[j, :n] = torch.as_tensor(dd["secid"], device=device)
                cotx[j] = torch.as_tensor(dd["day_ctx"], device=device)
                mask[j, :n] = True
                offs.append(n)
            with _autocast(model.cfg.amp, device):
                res = model(feat, secid, cotx, mask)
            emb = res["emb"].float().cpu().numpy()
            for j, n in enumerate(offs):
                out.append(np.ascontiguousarray(emb[j, :n]))
    return out
