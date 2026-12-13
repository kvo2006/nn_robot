"""M1 1m-path encoder for F3 (PLAN-20261211i §4.4; TRIALS T-20261211-23 A9).

Reads per-event intraday paths from the frozen E2DS2 frame
(``data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet``) -- day
window ``path_day`` (128 bars) and evening window ``path_eve`` (64 bars) plus
their missing-bar masks (``path_day_mask`` / ``path_eve_mask``).  It is a small
causal TCN (dilated causal conv + residual), fp32 (A8), parameter count
deliberately kept ``<= ~50k`` (regularisation + determinism budget).

Only ``events_e2.parquet`` is read (A9: NEVER the 130M-row 1m lake); masks = bar
absence.  The encoder is train/val-aware through the caller (no test segment in
E2DS2 by construction).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    """Dilated causal 1-D conv + GELU + residual (padding on the past side)."""

    def __init__(self, d: int, dilation: int, kernel: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(d, d, kernel, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # left-pad so the causal conv keeps the exact input length
        # (pad = (kernel-1)*dilation gives a causal receptive field);
        out = self.drop(self.act(self.conv(F.pad(x, (self.pad, 0)))))
        return x + out


class M1Encoder(nn.Module):
    """Causal TCN over the E2DS2 1m paths -> per-event embedding vector.

    Inputs
    ------
    day    : (N, day_len)   day-window path (1m, R-normalised by the caller)
    dmask  : (N, day_len)   0/1 missing-bar mask
    eve    : (N, eve_len)   evening-window path
    emask  : (N, eve_len)   0/1 missing-bar mask

    Output
    ------
    (N, out_dim) fp32 event embedding.  Missing bars are masked to 0 before the
    conv and a per-sample wide-view summary ``[nanmean, nanstd, nanpct, frac]``
    is appended so absent windows still carry information.
    """

    def __init__(
        self,
        day_len: int = 128,
        eve_len: int = 64,
        d_model: int = 32,
        n_layers: int = 3,
        kernel: int = 3,
        dropout: float = 0.1,
        out_dim: int = 16,
    ):
        super().__init__()
        self.day_len = day_len
        self.eve_len = eve_len
        self.d_model = d_model
        self.day_proj = nn.Conv1d(1, d_model, 1)
        self.eve_proj = nn.Conv1d(1, d_model, 1)
        self.day_blocks = nn.ModuleList(
            [CausalBlock(d_model, dilation=2 ** l, kernel=kernel,
                         dropout=dropout) for l in range(n_layers)])
        self.eve_blocks = nn.ModuleList(
            [CausalBlock(d_model, dilation=2 ** l, kernel=kernel,
                         dropout=dropout) for l in range(n_layers)])
        # 2 window pools (d_model each) + 2 wide summaries (4 each)
        self.head = nn.Linear(2 * d_model + 8, out_dim)

    def forward(
        self,
        day: torch.Tensor,
        dmask: torch.Tensor,
        eve: torch.Tensor,
        emask: torch.Tensor,
    ) -> torch.Tensor:
        N = day.shape[0]
        day = day.to(dtype=torch.float32)
        eve = eve.to(dtype=torch.float32)
        dm = dmask.to(dtype=torch.float32)
        em = emask.to(dtype=torch.float32)
        day = day * dm
        eve = eve * em
        d = self.day_proj(day.unsqueeze(1))
        e = self.eve_proj(eve.unsqueeze(1))
        for blk in self.day_blocks:
            d = blk(d)
        for blk in self.eve_blocks:
            e = blk(e)
        # wide-view summary per window (mask-aware)
        def _sum(df: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            cnt = m.sum(dim=1).clamp(min=1.0)
            mean = (df * m).sum(dim=1) / cnt
            sq = ((df * m) ** 2).sum(dim=1) / cnt
            var = (sq - mean ** 2).clamp(min=0.0)
            std = var.sqrt()
            # masked min/max via +/-inf sentinel (NO +/-1e9 sentinel: with
            # 592/784 empty eve windows it fed the head -> z ~1e8 -> the loss
            # diverged); fully-masked windows fall back to mean (bounded).
            pmask_min = torch.where(m.bool(), df, torch.full_like(
                df, float("inf")))
            pmin = pmask_min.min(dim=1).values
            pmask_max = torch.where(m.bool(), df, torch.full_like(
                df, float("-inf")))
            pmax = pmask_max.max(dim=1).values
            pmin = torch.where(torch.isfinite(pmin), pmin, mean)
            pmax = torch.where(torch.isfinite(pmax), pmax, mean)
            frac = cnt / df.shape[1]
            return torch.stack([mean, std, pmin, pmax], dim=1)  # (N,4)
        ds = _sum(day, dm)
        es = _sum(eve, em)
        d_pool = d.mean(dim=2)
        e_pool = e.mean(dim=2)
        z = torch.cat([d_pool, e_pool, ds, es], dim=1)  # (N, 2*d_model+8)
        return self.head(z)


def count_params(m: nn.Module) -> int:
    return sum(int(p.numel()) for p in m.parameters())
