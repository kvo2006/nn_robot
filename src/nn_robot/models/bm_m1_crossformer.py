"""B4 — M1 кросс-секционный Transformer + M4 лёгкий GRU на `df-b1` (PLAN-20261221u, пре-рег T-20261221-75).

Две sequence-модели поверх immutable ``df-b1-20261221`` (payload ``a3df12aa…``, 1 197 785 obs /
20 087 слотов / 153 имён, hard-cut ≤ VAL_END 2025-04-23, ``n_test = 0``; ``test`` не читается):

* **M1 (MASTER-подобный, ``M1Crossformer``):** per-name temporal encoder (ручной однонаправленный
  GRU по L=32 часовым барам, d=96, детерминирован по построению) → токен имени; **inter-stock
  self-attention** по именам слота (≤110 токенов + маркет-токен, 4 головы), блоки внутри слота
  изолируются аддитивной маской (никакого перемешивания между слотами / fold-границами); ветвь
  «внимание по 5m» (CLS-token поверх 36 токенов 5m-ветки); fusion; головы magnitude (4 порога
  big_2/4/6/8pct_H24) / barrier (3 класса {0=SL,1=TP,2=timeout}) / direction / ev.
* **M4 (``M4Gru``):** GRU d=64 по 32 барам + конкатенация с кросс-секционными рангами (cross 31);
  те же головы; **без inter-stock attention** (ablation-by-construction; ≈×5–10 дешевле M1).

Протокол (пре-рег T-20261221-75): purged walk-forward CV 8 фолдов (purge 8 / embargo 24 own-bar,
fold 0 warm-up); relabel train+val → единый train; 5 сидов {7,11,15,19,23} усредняются;
фикс. число эпоф (без early stop по eval — честный OOF); bf16 AMP; детерминизм
(``deterministic_torch`` + импутация/стандартизация без RNG); OOF-S матрица
(slot × name) → судья v2/v3(floor=None). Скор книги — голова ``ev`` (регрессия на
z-нормированный ``ret_net_h24``; аффинное преобразование — ранжирование судьи неизменно).

Импутация/стандартизация — медиана/mean/std по train-фолду (соглашение B3): для каждого канала
(seq 62, sub5 8, sub15 8, auc 4, cross 31) значения берутся по детерминированному шагу-подвыборке
train-строк (``STRIDE``), NaN → канальная медиана, затем z-score (train mean/std).

Определения/мотивы детерминизма:
* ручной ``GruEncoder`` — только линейные слои + активации (бит-детерминирован под
  ``torch.use_deterministic_algorithms(True)``; на этом GPU замерен байт-идентичным на RERUN);
* маска inter-stock строится из границ слотов аддитивно (без атомарных операций);
* бачитанг — слот-выровненный (из n1-протокола ``_epoch_blocks``/``_slot_batches``), seed×epoch rng
  numpy, без RNG в data-пути.

GPU обязателен (RULES 6): ``cuda_guard`` fail-fast; ``device='cpu'`` — только явно (тесты/smoke).
``test`` (≥ 2025-04-24) никогда не читается.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nn_robot.models import hh_n1_multitask as n1m
from nn_robot.models.tcn_v3 import _amp_ctx, cuda_available_torch, deterministic_torch

# ---------------------------------------------------------------------------
# frozen B4 hyper-parameters (pre-reg T-20261221-75; do not tune)
# ---------------------------------------------------------------------------
SEEDS_B4 = (7, 11, 15, 19, 23)

M1_D = 96
M1_HEADS = 4
M1_EPOCHS = 6
M1_BATCH = 4096
M1_LR = 1e-3
M1_WD = 1e-5

M4_D = 64
M4_EPOCHS = 8
M4_BATCH = 8192
M4_LR = 1e-3
M4_WD = 1e-5

SEQ_LEN = 32
N_HOUR_FEAT = 62
N_SUB5 = (36, 8)
N_SUB15 = (12, 8)
N_AUC = 4
N_CROSS = 31
BARRIER_CLASSES = 3
N_MAG = 4                     # big_2/4/6/8pct_H24
CROSS_MARKET: slice = slice(10, 31)     # mkt_ew_ret..overnight_gap_z (21 фичи маркет-токена)
STRIDE = 8                    # детерминистическая подвыборка train-строк для канальной статистики

# loss-веса голов (соглашение M0b/n1: ev доминирует — это ось судьи)
W_EV = 1.0
W_BAR = 0.5
W_MAG = 0.3
W_DIR = 0.3

M1_DEVICE = "cuda"
M4_DEVICE = "cuda"


def torch_device(device: str) -> str:
    """Нормализация device-строки протокола: 'gpu'|'cuda' -> 'cuda' (fail-fast, RULES 6)."""
    d = str(device).strip().lower()
    if d == "cpu":
        return "cpu"
    if d in ("gpu", "cuda"):
        if not cuda_available_torch():
            raise RuntimeError(
                "B4 sequence model: device='gpu' requested but CUDA unavailable "
                "(RULES 6); no silent CPU fallback")
        return "cuda"
    raise ValueError(f"unknown B4 device {device!r} (use 'gpu' or 'cpu')")


def cuda_guard() -> None:
    if not cuda_available_torch():
        raise RuntimeError(
            "B4 sequences require CUDA (RULES 6); device='cpu' только явно (тесты/smoke)")


# ---------------------------------------------------------------------------
# канальная статистика импутации/стандартизации по train-фолду (без RNG)
# ---------------------------------------------------------------------------

def _nanmed_mean_std(x: np.ndarray, axis: tuple[int, ...]):
    """(chunk-независимые) канальные median/mean/std по последней оси и ``axis``.

    ``x`` — (..., F); медиана — по всем остальным осям; all-NaN канал → median 0,
    std < 1e-9 → 1.0.  Возвращает ``(med, mn, sd)`` формы (F,).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=axis)
    med = np.where(np.isfinite(med), med, 0.0)
    xi = np.where(np.isfinite(x), x, np.broadcast_to(med, x.shape))
    mn = np.nanmean(xi, axis=axis)
    sd = np.nanstd(xi, axis=axis)
    sd = np.where(np.isfinite(sd) & (sd >= 1e-9), sd, 1.0)
    return med.astype(np.float32), mn.astype(np.float32), sd.astype(np.float32)


def input_stats(mm: dict, rows: np.ndarray, stride: int = STRIDE, chunk: int = 40_000) -> dict:
    """Per-channel (median, mean, std) по детерминированной подвыборке ``rows[::stride]``.

    ``rows`` — глобальные row-id, ТОЛЬКО train-фолда.  Ключи: seq(62), sub5(8),
    sub15(8), auc(4), cross(31).  Канал = последняя ось тензора.  Без RNG.
    """
    idx = np.asarray(rows, dtype=np.int64)[::int(stride)]
    if len(idx) < 16:
        raise ValueError(f"B4: слишком мало train-строк для статистики ({len(idx)})")

    def _chunk_gather(name: str, axis: tuple[int, ...]) -> tuple[np.ndarray, ...]:
        parts = []
        for s in range(0, len(idx), int(chunk)):
            e = min(len(idx), s + int(chunk))
            parts.append(np.asarray(mm[name][idx[s:e]], dtype=np.float32))
        full = np.concatenate(parts, axis=0)
        return _nanmed_mean_std(full, axis)

    return {
        "seq": _chunk_gather("hourly_seq.raw", (0, 1)),
        "sub5": _chunk_gather("subhour_5m.raw", (0, 1)),
        "sub15": _chunk_gather("subhour_15m.raw", (0, 1)),
        "auc": _chunk_gather("subhour_auc.raw", (0,)),
        "cross": _chunk_gather("cross_section.raw", (0,)),
    }


# ---------------------------------------------------------------------------
# слот-выровненный батчинг (реюз n1-протокола) + границы слотов для attention
# ---------------------------------------------------------------------------

def slot_segments(rows: np.ndarray, slot_of: np.ndarray) -> list[tuple[int, int]]:
    """Границы непрерывных слот-блоков среди ``rows`` (df-b1 rows уже сгруппированы по слоту).

    Возвращает [(a, b), ...] по индексам в ``rows``.  Предполагает, что ``rows`` —
    конкатенация целых слот-блоков (so из ``_epoch_blocks``/``_slot_batches``).
    """
    st = np.asarray(slot_of, dtype=np.int64)[rows]
    bounds = np.flatnonzero(np.r_[True, st[1:] != st[:-1], True])
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]


def prediction_batches(pr_rows: np.ndarray, slot_of: np.ndarray,
                       batch_rows: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Слот-выровненные батчи предсказания для eval-строк (порядок сохранён).

    ``pr_rows`` — глобальные row-id eval-блока (произвольный порядок).  Возвращает
    ``(batches, sorted_pr)``: ``batches`` — список ndarray с строками, каждый батч —
    конкатенация целых слот-блоков (≤ batch_rows); ``sorted_pr`` — строки, упорядоченные
    по слоту; предсказание батча ``k`` ложится в ``sorted_pr`` последовательно (cumsum).
    """
    pr = np.asarray(pr_rows, dtype=np.int64)
    st = np.asarray(slot_of, dtype=np.int64)[pr]
    order = np.argsort(st, kind="stable")
    pr_s = pr[order]
    segs = slot_segments(pr_s, slot_of)
    out: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    cur_n = 0
    for a, b in segs:
        if cur_n and cur_n + (b - a) > int(batch_rows):
            out.append(np.concatenate(cur))
            cur, cur_n = [], 0
        cur.append(pr_s[a:b])
        cur_n += b - a
    if cur:
        out.append(np.concatenate(cur))
    return out, pr_s


def _gather_batch(mm: dict, rows: np.ndarray) -> dict:
    """Батч df-b1 тензоров (float32) по глобальным row-id.  Без RNG."""
    return {
        "seq": np.asarray(mm["hourly_seq.raw"][rows], dtype=np.float32),
        "sub5": np.asarray(mm["subhour_5m.raw"][rows], dtype=np.float32),
        "sub15": np.asarray(mm["subhour_15m.raw"][rows], dtype=np.float32),
        "auc": np.asarray(mm["subhour_auc.raw"][rows], dtype=np.float32),
        "cross": np.asarray(mm["cross_section.raw"][rows], dtype=np.float32),
    }


def _impute_z(dev, batch: dict, stats: dict, which: str) -> torch.Tensor:
    """NaN→медиана (канал) + z-score (train mean/std) одного тензора батча на GPU."""
    arr = batch[which]
    med, mn, sd = stats[which]
    x = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
    med_t = torch.from_numpy(med).to(dev)
    mn_t = torch.from_numpy(mn).to(dev)
    sd_t = torch.from_numpy(sd).to(dev)
    x = torch.where(torch.isfinite(x), x, med_t)
    return (x - mn_t) / sd_t


def _batch_device(dev, batch: dict, stats: dict) -> dict:
    return {
        "seq": _impute_z(dev, batch, stats, "seq"),
        "sub5": _impute_z(dev, batch, stats, "sub5"),
        "sub15": _impute_z(dev, batch, stats, "sub15"),
        "auc": _impute_z(dev, batch, stats, "auc"),
        "cross": _impute_z(dev, batch, stats, "cross"),
    }


# ---------------------------------------------------------------------------
# архитектура: головы / sub-hour / GRU / inter-stock
# ---------------------------------------------------------------------------

class BmHeads(nn.Module):
    """Головы: ev (1, регрессия z-ret_net_h24 — скор судьи), barrier (3),
    magnitude (4 бинарных порога), direction (1).  ``feat`` — размер входа после fusion."""

    def __init__(self, feat: int, barrier_classes: int = BARRIER_CLASSES,
                 n_mag: int = N_MAG):
        super().__init__()
        self.norm = nn.LayerNorm(feat)
        self.ev = nn.Linear(feat, 1)
        self.barrier = nn.Linear(feat, int(barrier_classes))
        self.magnitude = nn.Linear(feat, int(n_mag))
        self.direction = nn.Linear(feat, 1)

    def forward(self, h):
        h = self.norm(h)
        return (self.ev(h).squeeze(-1), self.barrier(h),
                self.magnitude(h), self.direction(h).squeeze(-1))


class GruEncoder(nn.Module):
    """Однонаправленный ручной GRU по ``x`` (B, L, F) → последний скрытый (B, d).

    Детерминирован по построению: только Linear + sigmoid/tanh, никаких атомарных
    ядер → под ``torch.use_deterministic_algorithms(True)`` байт-повторяем (замерено на GPU).
    """

    def __init__(self, n_in: int, d: int):
        super().__init__()
        self.d = int(d)
        self.ih = nn.Linear(int(n_in), 3 * self.d)
        self.hh = nn.Linear(self.d, 3 * self.d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        h = torch.zeros(B, self.d, device=x.device, dtype=x.dtype)
        for t in range(L):
            gi = self.ih(x[:, t])
            gh = self.hh(h)
            r, z, n = (gi + gh).chunk(3, dim=-1)
            r = torch.sigmoid(r)
            z = torch.sigmoid(z)
            n = torch.tanh(n)
            h = (1 - z) * n + z * h
        return h


class MaskedSelfAttn(nn.Module):
    """Однослойная self-attention с аддитивной маской (n_heads; детерминированная)."""

    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        if self.dh * self.heads != self.d:
            raise ValueError(f"d {d} не делится на heads {heads}")
        self.qkv = nn.Linear(self.d, 3 * self.d)
        self.out = nn.Linear(self.d, self.d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """``x`` (B, L, d); ``mask`` (L, L) additive (0/ -inf) или None."""
        B, L, _ = x.shape
        H, dh = self.heads, self.dh
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, H, dh).transpose(1, 2)     # (B,H,L,dh)
        k = k.view(B, L, H, dh).transpose(1, 2)
        v = v.view(B, L, H, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / float(dh) ** 0.5
        if mask is not None:
            scores = scores + mask
        w = torch.softmax(scores, dim=-1)
        o = torch.matmul(w, v)                      # (B,H,L,dh)
        o = o.transpose(1, 2).reshape(B, L, self.d)
        return self.out(o)

    def seq_forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """2D-режим: одиночная последовательность ``x`` (L, d) с маской ``(L, L)``.

        Используется ``InterStock`` (токены имён слота + маркет-токен, L ≤ ~111).
        """
        L, _ = x.shape
        H, dh = self.heads, self.dh
        q, k, v = self.qkv(x).chunk(3, dim=-1)       # (L, d)
        q = q.view(L, H, dh).permute(1, 0, 2)         # (H, L, dh)
        k = k.view(L, H, dh).permute(1, 0, 2)
        v = v.view(L, H, dh).permute(1, 0, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / float(dh) ** 0.5
        scores = scores + mask
        w = torch.softmax(scores, dim=-1)
        o = torch.matmul(w, v)                        # (H, L, dh)
        o = o.permute(1, 0, 2).reshape(L, self.d)
        return self.out(o)


class SubHourEncoder(nn.Module):
    """Ветка sub-hour: 5m-внимание (CLS по 36 токенам) + 15m pool + аукционы → (B, d)."""

    def __init__(self, d: int):
        super().__init__()
        self.d = int(d)
        self.p5 = nn.Linear(N_SUB5[1], self.d)
        self.sa5 = MaskedSelfAttn(self.d, heads=4)
        self.p15 = nn.Linear(N_SUB15[1], self.d)
        self.pauc = nn.Linear(N_AUC, self.d)
        self.fuse = nn.Linear(3 * self.d, self.d)

    def forward(self, sub5: torch.Tensor, sub15: torch.Tensor,
                auc: torch.Tensor) -> torch.Tensor:
        B = sub5.shape[0]
        t5 = self.p5(sub5)                       # (B,36,d)
        cls = torch.zeros(B, 1, self.d, device=sub5.device, dtype=sub5.dtype)
        t5c = torch.cat([cls, t5], dim=1)
        t5a = self.sa5(t5c)
        cls5 = t5a[:, 0, :]                      # (B,d) — CLS после внимания по 5m-ветке
        p15 = self.p15(sub15).mean(dim=1)        # (B,d)
        a = self.pauc(auc)                       # (B,d)
        return self.fuse(torch.cat([cls5, p15, a], dim=-1))


class InterStock(nn.Module):
    """inter-stock self-attention по именам слота + маркет-токен.

    Строит последовательность токенов ``[market_k; name_a..name_{b-1}]`` для каждого
    слота-блока; аддитивная блочно-диагональная маска изолирует слоты (никакого
    смешивания между слотами/фолдами).  Возвращает обновлённые токены имён (B, d).
    """

    def __init__(self, d: int, heads: int = M1_HEADS):
        super().__init__()
        self.d = int(d)
        self.mkt_feat = nn.Linear(N_CROSS - CROSS_MARKET.start, self.d)
        self.mkt_param = nn.Parameter(torch.zeros(self.d))
        self.attn = MaskedSelfAttn(self.d, heads=int(heads))

    def forward(self, name: torch.Tensor, cross: torch.Tensor,
                seg: list[tuple[int, int]]) -> torch.Tensor:
        B, d = name.shape
        mkt = torch.tanh(self.mkt_feat(cross[:, CROSS_MARKET]) + self.mkt_param)
        tok_parts: list[torch.Tensor] = []
        n_tok = 0
        # len(name-позиций) == B; строим [B + n_seg] последовательность
        for a, b in seg:
            tok_parts.append(mkt[a:a + 1])
            tok_parts.append(name[a:b])
        T = torch.cat(tok_parts, dim=0)          # (B+n_seg, d)
        L = T.shape[0]
        mask = torch.full((L, L), float("-inf"), device=name.device, dtype=name.dtype)
        off = 0
        for a, b in seg:
            blk_len = 1 + (b - a)
            mask[off:off + blk_len, off:off + blk_len] = 0.0
            off += blk_len
        Ta = self.attn.seq_forward(T, mask)
        # извлечь обновлённые токены имён по их позициям
        out = torch.empty_like(name)
        off = 0
        for a, b in seg:
            blk_len = 1 + (b - a)
            out[a:b] = Ta[off + 1:off + blk_len]
            off += blk_len
        return out


class M1Crossformer(nn.Module):
    """M1: temporal GRU (d=96) → inter-stock attention + маркет-токен → fusion → heads.

    Флаги ``use_inter``/``use_subhour``/``use_cross`` задают абляции (--ablate, T-20261221-75):
    * ``use_inter=False`` — БЕЗ inter-stock attention (per-name GRU + subhour; аналог M4 по
      построению, но с d=96 и без кросс-конкатенации);
    * ``use_subhour=False`` — БЕЗ 5m/15m/аукционной ветви (только temporal + inter-stock);
    * ``use_cross=False`` — маркет-токен без кросс-секционных фич (обучаемый параметр + bias).
    """

    def __init__(self, d: int = M1_D, heads: int = M1_HEADS, *,
                 use_inter: bool = True, use_subhour: bool = True,
                 use_cross: bool = True):
        super().__init__()
        self.d = int(d)
        self.use_inter = bool(use_inter)
        self.use_subhour = bool(use_subhour)
        self.use_cross = bool(use_cross)
        self.temporal = GruEncoder(N_HOUR_FEAT, self.d)
        if self.use_subhour:
            self.subenc = SubHourEncoder(self.d)
        if self.use_inter:
            self.inter = InterStock(self.d, heads=int(heads))
        head_feat = self.d
        if self.use_subhour:
            head_feat += self.d
        self.heads = BmHeads(head_feat)

    def forward(self, seq, sub5, sub15, auc, cross, seg):
        name = self.temporal(seq)
        parts: list[torch.Tensor] = []
        if self.use_inter:
            cross_in = cross if self.use_cross else torch.zeros_like(cross)
            att = self.inter(name, cross_in, seg)
            parts.append(att)
        else:
            parts.append(name)
        if self.use_subhour:
            parts.append(self.subenc(sub5, sub15, auc))
        return self.heads(torch.cat(parts, dim=-1))


class M4Gru(nn.Module):
    """M4: temporal GRU (d=64) + sub-hour + кросс-секционные ранги; БЕЗ inter-stock attention."""

    def __init__(self, d: int = M4_D):
        super().__init__()
        self.d = int(d)
        self.temporal = GruEncoder(N_HOUR_FEAT, self.d)
        self.subenc = SubHourEncoder(self.d)
        self.cross_proj = nn.Linear(N_CROSS, self.d)
        self.heads = BmHeads(3 * self.d)

    def forward(self, seq, sub5, sub15, auc, cross, seg=None):
        name = self.temporal(seq)
        sub = self.subenc(sub5, sub15, auc)
        cs = self.cross_proj(cross)
        return self.heads(torch.cat([name, sub, cs], dim=-1))


# ---------------------------------------------------------------------------
# многоголовая потеря (маски по NaN-таргетам)
# ---------------------------------------------------------------------------

def _heads_loss(ev, bar, mag, direc, rows, t_ev, t_bar, t_mag, t_dir, device, weights):
    loss = torch.zeros((), dtype=torch.float32, device=device)
    fin_ev = torch.isfinite(t_ev[rows])
    if bool(fin_ev.any()):
        loss = loss + weights["ev"] * F.mse_loss(ev.float()[fin_ev],
                                                 t_ev[rows][fin_ev])
    fin_bar = torch.isfinite(t_bar[rows])
    if bool(fin_bar.any()):
        loss = loss + weights["barrier"] * F.cross_entropy(
            bar.float()[fin_bar], t_bar[rows][fin_bar].long())
    fin_mag = torch.isfinite(t_mag[rows])          # (B,4) all-or-none per head
    if bool(fin_mag.any()):
        mg = mag.float()[fin_mag]
        tgt = t_mag[rows][fin_mag]
        ok = torch.isfinite(tgt)
        if bool(ok.any()):
            loss = loss + weights["magnitude"] * F.binary_cross_entropy_with_logits(
                mg[ok], tgt[ok])
    fin_dir = torch.isfinite(t_dir[rows])
    if bool(fin_dir.any()):
        loss = loss + weights["direction"] * F.binary_cross_entropy_with_logits(
            direc.float()[fin_dir], t_dir[rows][fin_dir])
    return loss


def _direction_target(y_dir: np.ndarray) -> np.ndarray:
    """dir_h24 (±1/NaN) -> бинарный 0/1 (NaN сохр.) для BCE."""
    y = np.asarray(y_dir, dtype=np.float64).copy()
    fin = np.isfinite(y)
    return np.where(fin, (y > 0.0).astype(np.float32), np.nan)


# ---------------------------------------------------------------------------
# детерминированный фит одного сида + OOF-предсказание
# ---------------------------------------------------------------------------

def _epoch_blocks(tr_fr, slot_of, rng):
    return n1m._epoch_blocks(tr_fr, slot_of, rng)


def _slot_batches(blocks, batch_rows):
    return n1m._slot_batches(blocks, int(batch_rows))


def fit_seed_sequence(factory_t, *, mm, stats, tr_fr, pr_rows, slot_t, y, seed,
                      device, n_epochs, batch_rows, lr, wd, weights,
                      use_csa: bool) -> np.ndarray:
    """Один сид моделей M1/M4: фикс. эпофы, seeded slot-батчи, bf16; ev-скор на eval.

    ``factory_t`` — вызываемый, возвращает ``nn.Module`` с сигнатурой
    ``forward(seq, sub5, sub15, auc, cross, seg)`` (для M1 seg — список границ слотов,
    для M4 seg может быть None).  ``slot_t`` — slot_of (N,).  Возвращает ev-скор на
    ``pr_rows`` (порядок совпадает с ``pr_rows``).
    """
    dev_name = torch_device(device)
    dev = torch.device(dev_name)
    if use_csa and dev_name != "cpu":
        cuda_guard()
    t_ev = torch.from_numpy(np.asarray(y["ev"], dtype=np.float32)).to(dev)
    t_bar = torch.from_numpy(np.asarray(y["barrier"], dtype=np.float32)).to(dev)
    t_mag = torch.from_numpy(np.asarray(y["magnitude"], dtype=np.float32)).to(dev)
    t_dir = torch.from_numpy(np.asarray(y["direction"], dtype=np.float32)).to(dev)

    with deterministic_torch(int(seed)):
        net = factory_t().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=float(lr),
                                weight_decay=float(wd))
        for ep in range(int(n_epochs)):
            rng = np.random.default_rng(int(seed) * 100_003 + int(ep))
            blocks = _epoch_blocks(tr_fr, slot_t, rng)
            net.train()
            for rows, _pairs in _slot_batches(blocks, batch_rows):
                batch = _gather_batch(mm, np.asarray(rows, dtype=np.int64))
                db = _batch_device(dev, batch, stats)
                seg = slot_segments(np.asarray(rows, dtype=np.int64), slot_t) \
                    if use_csa else None
                opt.zero_grad()
                with _amp_ctx(dev_name, True):
                    ev, bar, mg, dr = net(db["seq"], db["sub5"], db["sub15"],
                                          db["auc"], db["cross"], seg)
                    loss = _heads_loss(ev, bar, mg, dr, rows, t_ev, t_bar,
                                       t_mag, t_dir, dev, weights)
                loss.backward()
                opt.step()
    net.eval()
    batches, pr_sorted = prediction_batches(pr_rows, slot_t, batch_rows)
    res = np.full(len(pr_sorted), np.nan, dtype=np.float32)
    pos = 0
    with torch.no_grad():
        for rws in batches:
            batch = _gather_batch(mm, rws)
            db = _batch_device(dev, batch, stats)
            seg = slot_segments(rws, slot_t) if use_csa else None
            with _amp_ctx(dev_name, True):
                ev, _b, _mg, _dr = net(db["seq"], db["sub5"], db["sub15"],
                                       db["auc"], db["cross"], seg)
            n = len(rws)
            res[pos:pos + n] = ev.float().cpu().numpy()
            pos += n
    order_map = np.argsort(np.asarray(slot_t, dtype=np.int64)[pr_rows], kind="stable")
    inv_sorted = np.empty(len(pr_rows), dtype=np.int64)
    inv_sorted[order_map] = np.arange(len(pr_rows), dtype=np.int64)
    return res[inv_sorted]


def fit_predict_sequence(
    mm, stats, *, variant: str, tr: np.ndarray, pr: np.ndarray, y: dict,
    slot_of: np.ndarray, seed: int, device: str, n_epochs: int,
    batch_rows: int, lr: float, wd: float, weights: dict | None = None,
) -> dict:
    """OOF ev-скор одного сида для M1 ('m1') / M4 ('m4') / M1-абляций
    ('m1_no_interstock'|'m1_no_subhour'|'m1_no_cross').  Детерминированно.

    Абляции M1 (T-20261221-75): убирают inter-stock attention / sub-hour ветвь /
    кросс-секционные фичи маркет-токена (флаги ``M1Crossformer``).
    """
    variant = str(variant)
    if variant == "m1":
        factory_t = lambda: M1Crossformer()            # noqa: E731
        use_csa = True
    elif variant == "m4":
        factory_t = lambda: M4Gru()                    # noqa: E731
        use_csa = False
    elif variant == "m1_no_interstock":
        factory_t = lambda: M1Crossformer(use_inter=False)   # noqa: E731
        use_csa = False
    elif variant == "m1_no_subhour":
        factory_t = lambda: M1Crossformer(use_subhour=False)  # noqa: E731
        use_csa = True
    elif variant == "m1_no_cross":
        factory_t = lambda: M1Crossformer(use_cross=False)    # noqa: E731
        use_csa = True
    else:
        raise ValueError(f"unknown B4 variant {variant!r} "
                         f"(use 'm1'|'m4'|'m1_no_interstock'|'m1_no_subhour'|'m1_no_cross')")
    if str(device).strip().lower() in ("gpu", "cuda"):
        cuda_guard()
    tr_fr = np.asarray(tr, dtype=np.int64)
    tr_fr = tr_fr[np.isfinite(np.asarray(y["ev"], dtype=np.float64)[tr_fr])]
    pr_rows = np.asarray(pr, dtype=np.int64)
    slot_of = np.asarray(slot_of, dtype=np.int64)
    if len(tr_fr) < 64:
        raise ValueError(f"B4: too few finite-ev train rows ({len(tr_fr)})")
    w = dict(ev=W_EV, barrier=W_BAR, magnitude=W_MAG, direction=W_DIR) \
        if weights is None else dict(weights)
    score = fit_seed_sequence(
        factory_t, mm=mm, stats=stats, tr_fr=tr_fr, pr_rows=pr_rows,
        slot_t=slot_of, y=y, seed=int(seed), device=device,
        n_epochs=int(n_epochs), batch_rows=int(batch_rows), lr=float(lr),
        wd=float(wd), weights=w, use_csa=use_csa)
    return {"score": score, "variant": variant, "seed": int(seed),
            "n_train": int(len(tr_fr)), "use_csa": use_csa}


def resolve_y(mm: dict, tn: dict, tr_rows: np.ndarray) -> dict:
    """Целевые векторы B4 (NaN-preserving); ev — z-нормированный на train-фолде."""
    tgt = np.asarray(mm["targets.raw"], dtype=np.float32)
    y_ev = tgt[:, tn["ret_net_h24"]]
    y_z, mu, sg = _zscore_ev(y_ev, tr_rows)
    y_bar = tgt[:, tn["barrier_SL2_TP4_H24"]]
    mag = np.column_stack([tgt[:, tn[f"big_{p}pct_H24"]] for p in (2, 4, 6, 8)])
    y_dir = _direction_target(tgt[:, tn["dir_h24"]])
    return {"ev": y_z, "barrier": y_bar.astype(np.float32),
            "magnitude": mag.astype(np.float32), "direction": y_dir,
            "_z": (mu, sg)}


def _zscore_ev(y_ev: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, float, float]:
    """z-нормировка таргета ev на train-фолде (mean/std только по train; аффинная)."""
    y = np.asarray(y_ev, dtype=np.float64).copy()
    fin = np.isfinite(np.asarray(y_ev, dtype=np.float64)[rows])
    mu = float(np.mean(y_ev[rows][fin])) if fin.any() else 0.0
    sg = float(np.std(y_ev[rows][fin])) if fin.any() else 1.0
    if not np.isfinite(sg) or sg < 1e-12:
        sg = 1.0
    y[rows] = (y_ev[rows] - mu) / sg
    return y.astype(np.float32), mu, sg


__all__ = [
    "SEEDS_B4", "M1_D", "M1_HEADS", "M1_EPOCHS", "M1_BATCH", "M1_LR", "M1_WD",
    "M4_D", "M4_EPOCHS", "M4_BATCH", "M4_LR", "M4_WD", "SEQ_LEN", "N_HOUR_FEAT",
    "N_SUB5", "N_SUB15", "N_AUC", "N_CROSS", "BARRIER_CLASSES", "N_MAG",
    "CROSS_MARKET", "STRIDE", "W_EV", "W_BAR", "W_MAG", "W_DIR",
    "torch_device", "cuda_guard", "input_stats", "slot_segments",
    "prediction_batches", "_gather_batch", "_impute_z", "_batch_device",
    "BmHeads", "GruEncoder", "MaskedSelfAttn", "SubHourEncoder", "InterStock",
    "M1Crossformer", "M4Gru", "_heads_loss", "fit_seed_sequence",
    "fit_predict_sequence", "resolve_y",
]
