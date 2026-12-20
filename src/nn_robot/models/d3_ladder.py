"""D3 — L1..L5 model ladder on the immutable df-d2 cache (PLAN-20261219s, pre-reg T-20261219-64).

Shared fit/predict for the five ladder steps, all measured on the SAME purged
walk-forward folds (:func:`hg_d3_cv.cv_folds`) with ONE imputation protocol
(per-feature fold-train median; NN/ridge steps additionally z-score with the
fold-train mean/std — the freeze only mandates the imputation itself).

* **L1** ridge (sklearn, strong L2, ``solver='svd'`` — deterministic) on 37
  imputed features, target ``ret_net_h8``.
* **L2** GBDT *rank* (XGBRanker, objective ``rank:pairwise``, group = the
  trading-hour slot cross-section), the same features, cross-sectional
  ranking score.
* **L3** low-cap MLP (torch, GPU, bf16, deterministic, 5-seed ensemble, early
  stopping only on the common val) on imputed+z features; regression on
  ``ret_net_h8`` plus a probability head on ``tp_before_sl_24`` (Platt-
  calibrated on val, ECE <= 0.05 check).
* **L4** per-name causal TCN (small) + linear head on windows of own bars.
* **L5** TCN + cross-sectional attention over names of the same slot
  (self-excluded softmax attention, chunked, GPU).  The TCN encoder is trained
  end-to-end per row through its own regression/aux heads; the slot-attention
  head is trained on the current encoder's full contemporaneous cross-section
  (detached context), so the two stages share the learned per-name encoding.

NN fail-fast without CUDA.  Everything deterministic by ``seed``; 5 seeds are
averaged by the caller.  CPU-only steps (L1/L2) are tiny.  ``test`` >=
2025-04-24 is never read (the cache is hard-cut at VAL_END).
"""
from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nn_robot.models.tcn_v3 import (_amp_ctx, cuda_available_torch,
                                    deterministic_torch)

# ---------------------------------------------------------------------------
# frozen ladder hyper-parameters (pre-reg T-20261219-64; "факс до прогона")
# ---------------------------------------------------------------------------

SEEDS = (7, 11, 15, 19, 23)          # 5 torch seeds, averaged ensemble
NN_BATCH = 4096                      # fixed batches (L3)
TCN_BATCH = 4096                     # window batches (L4/L5)
NN_LR = 1e-3
NN_WD = 1e-5
NN_MAX_EPOCHS = 40
NN_PATIENCE = 6
NN_AUX_W = 0.5                       # BCE weight of the probability head
RIDGE_ALPHA = 10.0                   # strong L2 (freeze)
GBDT_N_EST = 150
GBDT_LR = 0.05
GBDT_DEPTH = 5
GBDT_SUBSAMPLE = 0.85
GBDT_COLSAMPLE = 0.85

TARGET_RET = "ret_net_h8"
TARGET_TP = "tp_before_sl_24"


def cuda_guard() -> None:
    """Fail-fast: the D3 NN ladder must run on CUDA (RULES 6, refuse CPU)."""
    if not cuda_available_torch():
        raise RuntimeError(
            "D3 NN ladder (L3/L4/L5) requires CUDA; refusing a silent CPU "
            "fallback (RULES 6, pre-reg T-20261219-64)")
    try:
        cap = torch.cuda.get_device_capability(0)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"CUDA present but unusable: {exc}") from exc
    if cap[0] < 8:
        raise RuntimeError(
            f"GPU sm_{cap[0]}{cap[1]} < sm_80: bf16 ladder not supported")


# ---------------------------------------------------------------------------
# L1 — ridge regression (deterministic)
# ---------------------------------------------------------------------------

def fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_pr: np.ndarray, *,
                      alpha: float = RIDGE_ALPHA) -> tuple[np.ndarray, dict]:
    """Ridge on fold-train rows with finite target; returns predictions + meta."""
    from sklearn.linear_model import Ridge
    X_tr = np.asarray(X_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    X_pr = np.asarray(X_pr, dtype=np.float64)
    ok = np.isfinite(y_tr)
    if int(ok.sum()) < 10:
        raise ValueError(f"L1: too few finite targets ({int(ok.sum())})")
    m = Ridge(alpha=float(alpha), solver="svd")     # svd -> deterministic
    m.fit(X_tr[ok], y_tr[ok])
    return m.predict(X_pr), {"alpha": alpha, "n_fit": int(ok.sum())}


# ---------------------------------------------------------------------------
# L2 — GBDT rank (XGBoost rank:pairwise, group = slot cross-section)
# ---------------------------------------------------------------------------

def fit_predict_gbdt_rank(X_tr, y_tr, slot_tr, X_pr, *,
                          n_estimators: int = GBDT_N_EST,
                          lr: float = GBDT_LR, max_depth: int = GBDT_DEPTH,
                          subsample: float = GBDT_SUBSAMPLE,
                          colsample: float = GBDT_COLSAMPLE,
                          seed: int = 0) -> tuple[np.ndarray, dict]:
    """XGBRanker trained on (rows, ret_net_h8) grouped by slot; predict scores.

    Fixed ``n_estimators`` (no early stop — keeps the step fully deterministic;
    the pre-reg permits early stopping only on the common val and does not
    require it for GBDT).  The output is the raw XGB ranking margin, monotone
    in the cross-sectional rank.
    """
    from xgboost import XGBRanker
    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    slot_tr = np.asarray(slot_tr, dtype=np.int64)
    fin = np.isfinite(y_tr)
    if int(fin.sum()) < 64:
        raise ValueError(f"L2: too few finite targets ({int(fin.sum())})")
    ord_ = np.lexsort((np.arange(len(slot_tr)), slot_tr))
    keep = ord_[fin[ord_]]
    Xs = X_tr[keep]
    ys = y_tr[keep]
    sids = slot_tr[keep]
    bounds = np.flatnonzero(np.r_[True, sids[1:] != sids[:-1], True])
    sizes = np.diff(bounds)
    if len(sizes) < 2:
        raise ValueError("L2: need >= 2 non-empty groups")
    m = XGBRanker(objective="rank:pairwise", n_estimators=int(n_estimators),
                  learning_rate=lr, max_depth=int(max_depth),
                  subsample=subsample, colsample_bytree=colsample,
                  tree_method="hist", verbosity=0, random_state=int(seed))
    m.fit(Xs, ys, group=sizes)
    pred = m.predict(np.asarray(X_pr, dtype=np.float32))
    return pred, {"n_estimators": int(n_estimators), "groups": int(len(sizes)),
                  "n_fit": int(len(Xs))}


# ---------------------------------------------------------------------------
# shared torch helpers
# ---------------------------------------------------------------------------

def _state_sha(model) -> str:
    buf = bytearray()
    sd = model.state_dict()
    for k in sorted(sd):
        buf += k.encode()
        buf += sd[k].detach().to("cpu", dtype=torch.float32).numpy().tobytes()
    return hashlib.sha256(bytes(buf)).hexdigest()


def _fixed_batches(n: int, batch_size: int) -> list[np.ndarray]:
    return [np.arange(s, min(s + batch_size, n))
            for s in range(0, n, batch_size)]


def _perm_batches(n: int, batch_size: int, seed: int, epoch: int
                  ) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed) * 100_003 + int(epoch))
    perm = rng.permutation(n)
    return [perm[s:s + batch_size] for s in range(0, n, batch_size)]


def _gather(X: np.ndarray, WI: np.ndarray | None, rows: np.ndarray,
            device: torch.device, windowed: bool) -> torch.Tensor:
    if windowed:
        assert WI is not None
        return torch.from_numpy(X[WI[rows]].copy()).to(device)
    return torch.from_numpy(X[rows].copy()).to(device)


# ---------------------------------------------------------------------------
# architectures
# ---------------------------------------------------------------------------

class MlpNet(nn.Module):
    """Low-capacity MLP for L3 (37 feats -> 48 -> 24 -> ret + aux logit)."""

    def __init__(self, n_feat: int = 37, hidden: tuple[int, int] = (48, 24),
                 aux: bool = True):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_feat, hidden[0]), nn.ReLU(),
                               nn.Linear(hidden[0], hidden[1]), nn.ReLU())
        self.ret = nn.Linear(hidden[1], 1)
        self.aux = nn.Linear(hidden[1], 1) if aux else None

    def forward(self, x):
        h = self.f(x)
        r = self.ret(h).squeeze(-1)
        a = self.aux(h).squeeze(-1) if self.aux is not None else None
        return r, a


class CausalBlock(nn.Module):
    """Causal dilated conv + residual + LayerNorm block (channel-last norm)."""

    def __init__(self, c: int, k: int = 2, dil: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(c, c, k, dilation=dil)
        self.pad = (k - 1) * dil
        self.norm = nn.LayerNorm(c)

    def forward(self, x):                     # x: [B, C, W]
        r = F.pad(x, (self.pad, 0))
        r = F.relu(self.conv(r))
        y = self.norm(r.transpose(1, 2)).transpose(1, 2)
        return y + x


class TcnNet(nn.Module):
    """Causal per-name TCN + linear heads (L4).  Input [B, W, F]."""

    def __init__(self, n_feat: int = 37, c: int = 32,
                 blocks: tuple[int, ...] = (1, 2, 4), aux: bool = True):
        super().__init__()
        self.e = nn.Conv1d(n_feat, c, 1)
        self.blocks = nn.ModuleList([CausalBlock(c, 2, d) for d in blocks])
        self.ret = nn.Linear(c, 1)
        self.aux = nn.Linear(c, 1) if aux else None

    def forward(self, x):                     # x: [B, W, F]
        h = self.e(x.transpose(1, 2))         # [B, F, W]
        for blk in self.blocks:
            h = blk(h)
        last = h[..., -1]
        r = self.ret(last).squeeze(-1)
        a = self.aux(last).squeeze(-1) if self.aux is not None else None
        return r, a


class CrossSlotAttn(nn.Module):
    """Self-excluded softmax cross-attention over names of a slot.

    ``E_perm`` holds per-row encodings ordered by slot (rows of each slot
    contiguous); ``starts``/``ends`` (len G+1) are the slot boundaries in that
    space.  Chunked padded batched attention; slots with a single name produce
    a zero context (the residual feature still feeds the head).
    """

    def __init__(self, c: int = 24):
        super().__init__()
        self.q = nn.Linear(c, c)
        self.k = nn.Linear(c, c)
        self.v = nn.Linear(c, c)
        self.scale = float(c) ** -0.5
        self.chunk = 512                       # slots per attention chunk

    def forward(self, E_perm: torch.Tensor, starts: np.ndarray,
                ends: np.ndarray) -> torch.Tensor:
        dev = E_perm.device
        n_slots = len(starts) - 1
        if n_slots < 1:
            raise ValueError(
                f"CrossSlotAttn: needs >= 1 slot (starts has {len(starts)})")
        Q = self.q(E_perm)
        K = self.k(E_perm)
        V = self.v(E_perm)
        M, c = E_perm.shape
        out = torch.empty_like(E_perm)
        s0 = 0
        while s0 < n_slots:
            s1 = min(n_slots, s0 + self.chunk)
            a = int(starts[s0])
            b = int(ends[s1 - 1])
            sub = starts[s0:s1 + 1].astype(np.int64) - a   # local boundaries
            ns_ = len(sub) - 1
            maxn = int((sub[1:] - sub[:-1]).max())
            idx = torch.full((ns_, maxn), -1, dtype=torch.long, device=dev)
            for t in range(ns_):
                ss, ee = int(sub[t]), int(sub[t + 1])
                if ee - ss > 0:
                    idx[t, :ee - ss] = torch.arange(ss, ee, device=dev)
            valid = idx >= 0
            m = idx.clamp(min=0)
            Qb = Q[a:b][m] * valid[..., None].float()
            Kb = K[a:b][m] * valid[..., None].float()
            Vb = V[a:b][m] * valid[..., None].float()
            logits = torch.bmm(Qb, Kb.transpose(1, 2)) * self.scale
            logits = logits.masked_fill(~valid[:, :, None], float("-inf"))
            logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
            eye = torch.eye(maxn, dtype=torch.bool, device=dev)
            logits = logits.masked_fill(eye[None], float("-inf"))
            # queries without any non-self valid key -> zero context (no NaN)
            has_key = (valid[:, :, None] & ~eye[None]).any(dim=2)
            attn = torch.softmax(logits, dim=-1)
            ctx = torch.bmm(attn, Vb)
            # single-name slots: softmax over all -inf -> NaN -> force 0 context
            ctx = torch.where(
                has_key[..., None],
                torch.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros_like(ctx))
            fr = idx.flatten()
            good = fr >= 0
            loc = fr[good]
            out[a:b].index_copy_(0, loc, ctx.reshape(-1, c)[good])
            s0 = s1
        return out


class TcnAttnNet(nn.Module):
    """TCN + cross-sectional slot attention (L5).

    The TCN encoder is trained per row through ``ret_row``/``aux_row`` heads;
    the slot-attention path (``ret``/``aux`` heads on the concatenation
    [E ; slot-attn(E)]) is trained on the current encoder's detached full
    cross-section.  Row space throughout (perm internally).
    """

    def __init__(self, n_feat: int = 37, c: int = 24,
                 blocks: tuple[int, ...] = (1, 2), aux: bool = True):
        super().__init__()
        self.e = nn.Conv1d(n_feat, c, 1)
        self.blocks = nn.ModuleList([CausalBlock(c, 2, d) for d in blocks])
        self.attn = CrossSlotAttn(c)
        self.ret_row = nn.Linear(c, 1)
        self.aux_row = nn.Linear(c, 1) if aux else None
        self.ret = nn.Linear(2 * c, 1)
        self.aux = nn.Linear(2 * c, 1) if aux else None

    def encoder(self, x) -> torch.Tensor:     # x: [B, W, F] -> [B, c]
        h = self.e(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return h[..., -1]

    def encode_all(self, X, WI, rows_batch: np.ndarray, device: torch.device,
                   batch: int = TCN_BATCH, detach: bool = False) -> torch.Tensor:
        outs = []
        grad = not detach
        with torch.set_grad_enabled(grad):
            for b in _fixed_batches(len(rows_batch), batch):
                rows = rows_batch[b]
                xb = _gather(X, WI, rows, device, windowed=True)
                enc = self.encoder(xb)
                outs.append(enc if detach else enc)
        E = torch.cat(outs, dim=0)
        return E

    def slot_head(self, E_all: torch.Tensor, perm: np.ndarray,
                  inv_perm: np.ndarray, starts: np.ndarray,
                  ends: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        E_perm = E_all[perm]
        ctx_perm = self.attn(E_perm, starts, ends)
        ctx = ctx_perm[inv_perm]
        h = torch.cat([E_all, ctx], dim=-1)
        r = self.ret(h).squeeze(-1)
        a = self.aux(h).squeeze(-1) if self.aux is not None else None
        return r, a

    def row_head(self, E_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.ret_row(E_all).squeeze(-1)
        a = self.aux_row(E_all).squeeze(-1) if self.aux_row is not None else None
        return r, a


# ---------------------------------------------------------------------------
# L3/L4 — shared deterministic training loop
# ---------------------------------------------------------------------------

def _batch_loss(net, xb, yb, ab, aux_w):
    with _amp_ctx(xb.device.type, True):
        r, al = net(xb)
        loss = F.mse_loss(r.float().ravel(), yb.float())
        if al is not None and ab is not None:
            fin = torch.isfinite(ab)
            if bool(fin.any()):
                loss = loss + aux_w * F.binary_cross_entropy_with_logits(
                    al.float().ravel()[fin], ab[fin])
    return r, al, loss


def fit_predict_nn(net_factory: Callable[[], nn.Module],
                   X: np.ndarray, WI: np.ndarray | None, *,
                   tr: np.ndarray, va: np.ndarray, pr: np.ndarray,
                   y: np.ndarray, a: np.ndarray | None,
                   seed: int, device: str = "cuda",
                   tmean: float = 0.0, tstd: float = 1.0,
                   windowed: bool = False, batch: int = NN_BATCH,
                   lr: float = NN_LR, wd: float = NN_WD,
                   max_epochs: int = NN_MAX_EPOCHS,
                   patience: int = NN_PATIENCE,
                   aux_w: float = NN_AUX_W,
                   keep_net: bool = False,
                   ) -> tuple:
    """Deterministic single-seed fit; early stop ONLY on the common val rows.

    Returns ``(pred, (best_epoch, best_val, aux_logits, state_sha))`` with
    ``pred`` the (P,) predictions on ``pr`` rows in original units.  With
    ``keep_net=True`` returns a third element — the fitted (best-state) net on
    CPU-ready form (used by the runner's latency probe).
    """
    cuda_guard()
    dev = torch.device(device)
    Xa = np.asarray(X, dtype=np.float32)
    ya = np.asarray(y, dtype=np.float64)
    aa = None if a is None else np.asarray(a, dtype=np.float32)

    tr_rows = np.asarray(tr, dtype=np.int64)
    va_rows = np.asarray(va, dtype=np.int64)
    pr_rows = np.asarray(pr, dtype=np.int64)
    tr_rows = tr_rows[np.isfinite(ya[tr_rows])]
    nt = len(tr_rows)
    if nt < 64:
        raise ValueError(f"NN seed {seed}: too few train rows ({nt})")

    opt = None
    best_val, best_state, best_ep = float("inf"), None, -1
    with deterministic_torch(int(seed)):
        # net created (initialized) inside the seeded context -> reproducible
        net = net_factory().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        for ep in range(max_epochs):
            net.train()
            for perm_ep in _perm_batches(nt, batch, seed, ep):
                rows = tr_rows[perm_ep]
                xb = _gather(Xa, WI, rows, dev, windowed)
                yb = torch.from_numpy(ya[rows]).to(dev)
                ab = None if aa is None else torch.from_numpy(aa[rows]).to(dev)
                opt.zero_grad()
                _r, _al, loss = _batch_loss(net, xb, yb, ab, aux_w)
                loss.backward()
                opt.step()
            # validation (common val slice) — for early stopping only
            net.eval()
            vloss = 0.0
            nv = 0
            with torch.no_grad():
                for vb in _fixed_batches(len(va_rows), batch):
                    rows = va_rows[vb]
                    xb = _gather(Xa, WI, rows, dev, windowed)
                    with _amp_ctx(device, True):
                        r, _al = net(xb)
                    yb = torch.from_numpy(ya[rows]).to(dev)
                    fin = torch.isfinite(yb)
                    if bool(fin.any()):
                        vloss += float(F.mse_loss(
                            r.float().ravel()[fin], yb.float()[fin],
                            reduction="sum").item())
                        nv += int(fin.sum())
            vloss = vloss / max(nv, 1)
            if vloss < best_val:
                best_val = vloss
                best_ep = ep
                best_state = {k: v.detach().cpu().clone()
                              for k, v in net.state_dict().items()}
            if ep - best_ep >= patience:
                break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone()
                      for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    p = np.full(len(pr_rows), np.nan)
    pa = np.full(len(pr_rows), np.nan)
    with torch.no_grad():
        for b in _fixed_batches(len(pr_rows), batch):
            rows = pr_rows[b]
            xb = _gather(Xa, WI, rows, dev, windowed)
            r, al = net(xb)
            p[b] = r.float().ravel().cpu().numpy() * tstd + tmean
            if al is not None:
                pa[b] = al.float().ravel().cpu().numpy()
    if keep_net:
        return p, (int(best_ep), round(float(best_val), 6), pa, _state_sha(net)), net
    return p, (int(best_ep), round(float(best_val), 6), pa, _state_sha(net))


def fit_seed_ensemble(net_factory, X, WI, *, tr, va, pr, y, a, seeds=SEEDS,
                      device="cuda", tmean=0.0, tstd=1.0, windowed=False,
                      batch=NN_BATCH, keep_net_last=False,
                      return_std: bool = False) -> tuple:
    """Fit ``seeds`` nets, average predictions; returns (mean_pred, metas).

    With ``keep_net_last=True`` returns a further element — the fitted net of
    the last seed (for the latency probe).  With ``return_std=True`` the
    ensemble standard deviation of the per-seed predictions (the D4
    uncertainty-abstention input, pre-reg T-20261219-65) is returned right
    after the mean.  Tuple layout: (mean, [std], metas, [net]) in that order.
    The default path (``return_std=False``, ``keep_net_last=False``) is
    byte-identical to the D3 canon — only optional extra outputs are added.
    """
    acc = np.zeros(len(pr))
    acc_sq = np.zeros(len(pr))
    n_seeds = len(seeds)
    metas = []
    last_net = None
    for sd in seeds:
        out = fit_predict_nn(net_factory, X, WI, tr=tr, va=va, pr=pr,
                             y=y, a=a, seed=sd, device=device,
                             tmean=tmean, tstd=tstd, windowed=windowed,
                             batch=batch, keep_net=keep_net_last
                             and sd == seeds[-1])
        p, meta = out[0], out[1]
        if keep_net_last and sd == seeds[-1]:
            last_net = out[2]
        acc += p
        if return_std:
            fin = np.isfinite(p)
            acc_sq[fin] += p[fin] ** 2     # sum of squares across seeds
        metas.append(meta)
    mean = acc / n_seeds
    tail: list = [metas]
    if return_std:
        mean_sq = acc_sq / n_seeds
        var = mean_sq - mean ** 2
        std = np.sqrt(np.maximum(var, 0.0))
        std[~np.isfinite(std)] = np.nan   # no finite seed pred -> unknown
        tail = [std, metas]
    if keep_net_last:
        tail.append(last_net)
    return (mean, *tail)


# ---------------------------------------------------------------------------
# L5 — per-epoch full-cross-section fit
# ---------------------------------------------------------------------------

def fit_predict_l5(net_factory, X, WI, *, tr, va, pr, y, a,
                   perm, inv_perm, starts, ends, seeds=SEEDS,
                   device="cuda", tmean=0.0, tstd=1.0,
                   max_epochs=25, patience=5,
                   aux_w: float = NN_AUX_W,
                   keep_net: bool = False) -> tuple:
    """L5 fit: one epoch = full-row encode + slot attention + heads.

    The decisive output is the **slot-head** prediction.  The per-name TCN
    encoder is trained end-to-end through its row regression/aux heads
    (minibatch accumulation, memory-bounded); the slot-attention head is
    trained on the current encoder's detached full contemporaneous
    cross-section.  Early stopping on the common val.  Returns
    ``(slot_pred, slot_aux_logits, metas)`` (plus the fitted net of the last
    seed with ``keep_net=True``).
    """
    cuda_guard()
    dev = torch.device(device)
    Xa = np.asarray(X, dtype=np.float32)
    ya = np.asarray(y, dtype=np.float64)
    aa = None if a is None else np.asarray(a, dtype=np.float32)
    all_rows = np.arange(len(Xa))
    tr_in = np.asarray(tr, dtype=np.int64)
    va_rows = np.asarray(va, dtype=np.int64)
    pr_rows = np.asarray(pr, dtype=np.int64)
    tr_fin = tr_in[np.isfinite(ya[tr_in])]
    nt = len(tr_fin)
    if nt < 64:
        raise ValueError(f"L5: too few train rows ({nt})")

    y_tr = torch.from_numpy(ya[tr_fin]).to(dev)
    a_tr = None if aa is None else torch.from_numpy(aa[tr_fin]).to(dev)
    y_va = torch.from_numpy(ya[va_rows]).to(dev)
    a_va = None if aa is None else torch.from_numpy(aa[va_rows]).to(dev)

    acc = np.zeros(len(pr_rows))
    acc_aux = np.zeros(len(pr_rows))
    metas = []
    for sd in seeds:
        best_val, best_state, best_ep = float("inf"), None, -1
        with deterministic_torch(int(sd)):
            net = net_factory().to(dev)          # init inside the seeded ctx
            opt = torch.optim.AdamW(net.parameters(), lr=NN_LR,
                                    weight_decay=NN_WD)
            for ep in range(max_epochs):
                net.train()
                opt.zero_grad()
                # --- row path: end-to-end encoder gradients (minibatches) ---
                for perm_ep in _perm_batches(nt, TCN_BATCH, sd, ep):
                    rows = tr_fin[perm_ep]
                    xb = _gather(Xa, WI, rows, dev, windowed=True)
                    yb = y_tr[perm_ep]
                    ab = None if a_tr is None else a_tr[perm_ep]
                    enc = net.encoder(xb)
                    r_row, al_row = net.row_head(enc)
                    loss = F.mse_loss(r_row.float().ravel(), yb.float())
                    if al_row is not None and ab is not None:
                        fin = torch.isfinite(ab)
                        if bool(fin.any()):
                            loss = loss + aux_w * F.binary_cross_entropy_with_logits(
                                al_row.float().ravel()[fin], ab[fin])
                    loss.backward()
                # --- slot path: detached current cross-section context ---
                E = net.encode_all(Xa, WI, all_rows, dev, detach=True)
                r_slot, al_slot = net.slot_head(E, perm, inv_perm, starts, ends)
                loss_s = F.mse_loss(r_slot[tr_fin].float(), y_tr.float())
                if al_slot is not None and a_tr is not None:
                    fin = torch.isfinite(a_tr)
                    if bool(fin.any()):
                        loss_s = loss_s + aux_w * F.binary_cross_entropy_with_logits(
                            al_slot[tr_fin].float()[fin], a_tr[fin])
                loss_s.backward()
                opt.step()
                # validation (common val) — for early stopping
                net.eval()
                with torch.no_grad():
                    E = net.encode_all(Xa, WI, all_rows, dev, detach=True)
                    r_slot, _al_slot = net.slot_head(E, perm, inv_perm,
                                                      starts, ends)
                    finv = torch.isfinite(y_va)
                    vloss = (float(F.mse_loss(
                        r_slot[va_rows].float()[finv], y_va[finv]).item())
                        if bool(finv.any()) else 0.0)
                if vloss < best_val:
                    best_val = vloss
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in net.state_dict().items()}
                if ep - best_ep >= patience:
                    break
        if best_state is None:
            # defensively guard a degenerate (always-NaN) val path
            best_state = {k: v.detach().cpu().clone()
                          for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            E = net.encode_all(Xa, WI, all_rows, dev, detach=True)
            r_slot, al_slot = net.slot_head(E, perm, inv_perm, starts, ends)
        p = (r_slot[pr_rows].float().cpu().numpy() * tstd + tmean)
        acc += p
        acc_aux += al_slot[pr_rows].float().cpu().numpy()
        metas.append({"best_epoch": int(best_ep),
                      "best_val": round(float(best_val), 6),
                      "state_sha": _state_sha(net)})
    if keep_net:
        return acc / len(seeds), acc_aux / len(seeds), metas, net
    return acc / len(seeds), acc_aux / len(seeds), metas


# ---------------------------------------------------------------------------
# latency (300 names per slot, ADR-0040 budget p50 <= 10 s / p95 <= 30 s)
# ---------------------------------------------------------------------------

def latency300(net, X: np.ndarray, WI: np.ndarray | None, slot_sets,
               *, windowed: bool, slot_attn: bool = False,
               device: str = "cuda", n_slots: int = 32,
               batch: int = 1024) -> dict:
    """Measure per-slot inference over ≈300 names (the live slot width).

    ``slot_sets`` — list of row arrays, each ≤ 300 rows of one trading-hour
    slot (the real per-slot cross-section).  For L3/L4 the slot's rows are
    predicted in fixed batches (flat / windowed); for L5 the whole per-slot
    cross-section is encoded and the slot-attention head is applied on the
    single slot group — the real deployment path.  Returns the per-slot wall
    times (ms) with p50/p95/p99 + peak GPU memory.
    """
    import torch as _t
    dev = torch.device(device)
    net.eval()
    times: list[float] = []
    nobs: list[int] = []
    with _t.no_grad():
        for rows in slot_sets[:n_slots]:
            if len(rows) == 0:
                continue
            t0 = _t.cuda.Event(enable_timing=True)
            t1 = _t.cuda.Event(enable_timing=True)
            t0.record()
            if slot_attn:
                E = net.encode_all(X, WI, np.asarray(rows, dtype=np.int64),
                                   dev, batch=batch, detach=True)
                starts = np.array([0, len(rows)], dtype=np.int64)  # G+1
                ends = np.array([len(rows)], dtype=np.int64)       # G
                r, _al = net.slot_head(E, np.arange(len(rows)),
                                       np.arange(len(rows)), starts, ends)
                r.sum().item()
            else:
                for b in _fixed_batches(len(rows), batch):
                    xb = _gather(X, WI, np.asarray(rows, dtype=np.int64)[b],
                                 dev, windowed)
                    r, _al = net(xb)
                    r.sum().item()
            t1.record()
            _t.cuda.synchronize()
            times.append(float(t0.elapsed_time(t1)))
            nobs.append(int(len(rows)))
    arr = np.asarray(times, dtype=float)
    pct = lambda p: round(float(np.percentile(arr, p)), 3) if len(arr) else None
    return {
        "n_slots": int(len(arr)),
        "names_per_slot": {"min": int(min(nobs)), "max": int(max(nobs))}
        if nobs else None,
        "ms_per_slot": {"mean": round(float(arr.mean()), 3) if len(arr) else None,
                        "p50": pct(50), "p95": pct(95), "p99": pct(99)},
        "s_300_ok": bool(pct(50) is not None and pct(50) <= 10_000
                         and pct(95) is not None and pct(95) <= 30_000),
    }


# ---------------------------------------------------------------------------
# calibration / ECE
# ---------------------------------------------------------------------------

def platt_fit(logits: np.ndarray, labels: np.ndarray):
    """Platt scaling: P = sigmoid(a*logit + b) fit by logistic regression."""
    from sklearn.linear_model import LogisticRegression
    fin = np.isfinite(logits) & np.isfinite(labels)
    if int(fin.sum()) < 20:
        raise ValueError("too few labels for Platt calibration")
    m = LogisticRegression(C=1e4, solver="lbfgs", max_iter=2000)
    m.fit(logits[fin].reshape(-1, 1), labels[fin].astype(int))
    return float(m.coef_.ravel()[0]), float(m.intercept_.ravel()[0])


def platt_apply(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) * a + b
    return 1.0 / (1.0 + np.exp(-z))


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (quantile bins, diagnostic)."""
    fin = np.isfinite(probs) & np.isfinite(labels)
    p = probs[fin]
    lab = labels[fin].astype(float)
    n = len(p)
    if n < 20 or n_bins < 1:
        return float("nan")
    order = np.argsort(p)
    bounds = np.quantile(p[order], np.linspace(0.0, 1.0, n_bins + 1))
    bounds[0] = -np.inf
    bounds[-1] = np.inf
    bidx = np.digitize(p[order], bounds[1:-1])
    errs = []
    for b in range(n_bins):
        idx = order[bidx == b]
        if len(idx) == 0:
            continue
        errs.append(abs(float(lab[idx].mean()) - float(p[idx].mean())))
    return float(np.mean(errs)) if errs else float("nan")


__all__ = ["SEEDS", "TARGET_RET", "TARGET_TP", "cuda_guard",
           "fit_predict_ridge", "fit_predict_gbdt_rank",
           "MlpNet", "TcnNet", "TcnAttnNet",
           "fit_predict_nn", "fit_seed_ensemble", "fit_predict_l5",
           "platt_fit", "platt_apply", "ece", "latency300"]
