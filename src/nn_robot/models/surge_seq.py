"""SURGE P3 — детерминированные sequence-ранкеры на df-c1 (PLAN-20261224v, P3,
пре-рег T-20261224-85 + AMEND-5, 2026-12-25).

Волна P3: первичный кандидат — последовательный контекст (120 предыдущих баров × 8
каналов PIT-фич) + кросс-секционное внимание по именам слота + market token.
Модуль реализует два самостоятельных sequence-блока explicit-math на чистом
PyTorch (fp32, без fused-SDPA/AMP/custom-kernels) + агрегатный путь для абляции
«120 → агрегаты» (mean/std/skew по каналам):

1. **xLSTM-подобный** (:class:`XLstmEncoder`) — млLSTM в духе Beck et al. 2024:
   гейты i/f/o, дискретно-временная матричная память ``C`` (rank-1 outer-product
   update ``C_t = f_t∘C_{t-1} + i_t·(v_t ⊗ k_t)``) и нормировочный вектор ``n_t``
   (``n_t = f_t∘n_{t-1} + i_t·k_t``); чтение ``h'_t = C_t·q_t / max{|n_t·q_t|, 1}``,
   ``h_t = o_t∘tanh(h'_t)``.  Линейная развёртка по ``L`` (без CUDA-кернелов).
2. **Mamba-подобный** (:class:`MambaEncoder`) — selective SSM в дискретном виде
   (ZOH): ``Ā_t = exp(A·Δ_t) ∈ (0,1]``, ``h_t = Ā_t∘h_{t-1} + B_t ⊗ u_t`` (state ``[B,d,d_n]``,
   outer-product вход, contraction-чтение), ``y_t = C_t·h_t + D∘u_t``;
   параметризация Δ/B/C через Linear на входе, развёртка по ``L``.
3. **Cross-sectional attention** (:class:`SeqCrossAttn`) — per-slot: имена слота
   мини-батча + средний маркет-токен (ew-вектор слота), само-исключающая маска,
   explicit-math, chunked по слотам (мотив ``d3_ladder.CrossSlotAttn`` /
   ``bm_m1_crossformer.InterStock``).
4. **Агрегатный путь** — ``aggregate_sequence`` + IMU (impute fold-train median +
   channel z) + rank-MLP (:func:`fit_predict_aggregate_rank`): абляция-контроль
   вклада именно последовательностной формы.

Контракт входа (AMEND-5): ``Seq`` = float32 ``[N, L=120, C=8]`` (каналы:
``ret_1h, rv_1m, vol_z, vwap_dev, range_pos, ret_overnight, amihud, ew_mkt_ret_1h``),
NaN = баров нет в истории; маска ``isfinite(Seq)``.  Модели САМИ impute
(fold-train median по каналам) и standardize (channel z) входа — пути sequence и
aggregate раздельно, внутри fit (статистики только по train-части).

Гарантии: детерминизм (``deterministic_torch(seed_i)`` на каждый сид, fp32, без
AMP/fused; ни глобального numpy-RNG в фитах — только seeded per-epoch ``rng =
default_rng(seed*100_003+epoch)``, как N1/surge_model); GPU fail-fast
(``device='gpu'`` без CUDA -> RuntimeError, без тихого CPU); ``test`` не читается
(модуль не читает файлов данных — всё отдаёт харнесс; n_test=0, ADR-0044).

Примечание по cross-секции на predict: контрактное имя ``fit_predict_*_rank``
(см. AMEND-5) не несёт ``slot_of`` predict-строк, но кросс-секционное внимание
обязано группировать имена по слотам (иначе — внутрифицирование bars разных
слотов eval-фолда, forward-контаминация).  Поэтому добавлен **необязательный**
kwarg ``slot_of_pr``: при передаче predict-батчи слот-выровненные (честная
per-slot cross-секция); без него — резервный режим «весь пред-батч = один слот»
(детерминирован, только для smoke/совместимости).  Оркестратору передать
``slot_of_pr`` в реальном прогоне.
"""
from __future__ import annotations

import itertools
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nn_robot.models.hh_n1_multitask import (
    _epoch_blocks,
    _slot_batches,
    torch_device,
)
from nn_robot.models.surge_model import (
    INNER_EMBARGO_SLOTS,
    INNER_PURGE_SLOTS,
    MIN_NAMES,
    MIN_TRAIN_MLP,
    _as_mask,
    _cand_key,
    _rank_pairwise_loss,
    fit_predict_mlp_rank,
    inner_purged_split,
    select_mlp_hyperparams,
    slot_rank_ic,
)
from nn_robot.models.tcn_v3 import deterministic_torch

# ---------------------------------------------------------------------------
# frozen константы (пре-рег AMEND-5; не тюнятся здесь)
# ---------------------------------------------------------------------------

SEEDS_MLP = (7, 11, 15, 19, 23)       # 5 сидов (повторяется для всех путей)
XLSTM_K = 8                            # key dim xLSTM-блока (фикс, не в grid)
MAMBA_N = 8                            # selective dim Mamba-блока (фикс)
SEQ_WD = 1e-5                          # weight decay sequence-ранкеров
SEQ_GRAD_CLIP = 1.0                    # clip_grad_norm_ (детерм., защита развёртки)
SEQ_BATCH = 4096                       # rows на slot-выровненный train-батч (AMEND-6: 4096 для осуществимости GPU ≤ бюджета)
PRD_BATCH = 4096                       # rows на predict-батч (no_grad) (AMEND-6)
ATTN_CHUNK = 256                       # слотов на chunk кросс-секции

DEFAULT_XLSTM_GRID: dict[str, list] = {
    "d": [16, 32],                     # d_embed
    "lr": [3e-4, 1e-3],
    "epochs": [4],                     # AMEND-6: 4 эпохи (прецедент P2-MLP;
                                       # 8 эпох на 1.2M×120 не влезают в GPU-бюджет)
}
DEFAULT_MAMBA_GRID: dict[str, list] = {
    "d": [16, 32],
    "lr": [3e-4, 1e-3],
    "epochs": [4],                     # AMEND-6: см. выше
}
XLSTM_DEFAULT_HP = {"d": 32, "lr": 1e-3, "epochs": 4}
MAMBA_DEFAULT_HP = {"d": 32, "lr": 1e-3, "epochs": 4}
AGG_DEFAULT_HP = {"n_epochs": 8, "lr": 1e-3, "dropout": 0.1}


# ---------------------------------------------------------------------------
# агрегация «120 → агрегаты» (mean/std/skew по каналам; векторно, без RNG)
# ---------------------------------------------------------------------------

def aggregate_sequence(Seq: np.ndarray) -> np.ndarray:
    """``[N, L, C] -> [N, C*3]`` float32: по каждому каналу mean/std/skew по T.

    По финитным значениям бара (NaN пропускаются); если по каналу финитных баров
    нет — соответствующая ячейка NaN.  ``std`` — population (ddof=0); ``skew`` —
    population-асимметрия ``E[((x-mean)/sd)^3]``, NaN когда финитных баров < 2
    или ``sd == 0``.  Векторизовано по N (детерминированно, без RNG).
    """
    S = np.asarray(Seq, dtype=np.float32)
    if S.ndim != 3:
        raise ValueError(
            f"aggregate_sequence: Seq должен быть [N,L,C], got {S.shape}")
    N, _L, C = S.shape
    out = np.full((N, C * 3), np.nan, dtype=np.float32)
    tiny = np.finfo(np.float32).eps
    for c in range(int(C)):
        col = S[..., c].astype(np.float32)           # [N, L]
        m = np.isfinite(col)
        cnt = m.sum(axis=1).astype(np.float32)       # [N]
        nz = np.maximum(cnt, 1.0)
        sums = np.where(m, col, np.float32(0.0)).sum(axis=1)
        mean = sums / nz
        sumsq = np.where(m, col * col, np.float32(0.0)).sum(axis=1)
        var = (sumsq / nz - mean * mean)
        var = np.maximum(var, np.float32(0.0))
        sd = np.sqrt(var)
        out[:, c] = np.where(cnt > 0, mean, np.nan)
        out[:, C + c] = np.where(cnt > 0, sd, np.nan)
        z = np.where(m, (col - mean[:, None])
                     / np.maximum(sd[:, None], tiny), np.float32(0.0))
        sk = np.where(m, z * z * z, np.float32(0.0)).sum(axis=1) / nz
        valid = (cnt >= 2) & (sd > 0)
        out[:, 2 * C + c] = np.where(valid, sk, np.nan)
    return out


# ---------------------------------------------------------------------------
# impute + standardize (по каналам, статистики только по train-части)
# ---------------------------------------------------------------------------

def _seq_stats(Seq: np.ndarray, sel) -> dict:
    """Per-channel (медиана, mean, std) по финитным значениям train-строк.

    ``sel`` — bool-маска или int-индексы строк train (обычно finite-rank).
    Канал без финитных значений -> median=0, mean=0, std=1 (safe, детерминированно).
    """
    S = np.asarray(Seq, dtype=np.float32)
    if S.ndim != 3:
        raise ValueError(f"_seq_stats: ожидается [N,L,C], got {S.shape}")
    N, _L, C = S.shape
    m = np.zeros(N, dtype=bool)
    m[np.asarray(sel, dtype=np.int64).ravel()] = True
    sub = S[m]
    median = np.zeros(C, dtype=np.float64)
    mean = np.zeros(C, dtype=np.float64)
    std = np.ones(C, dtype=np.float64)
    fin = np.isfinite(sub)
    for c in range(int(C)):
        vals = sub[..., c][fin[..., c]]
        if vals.size == 0:
            continue
        median[c] = float(np.median(vals))
        mean[c] = float(np.mean(vals))
        sd = float(np.std(vals))
        if not (sd > 0.0):
            sd = 1.0
        std[c] = sd
    return {"median": median, "mean": mean, "std": std}


def _apply_impute_z(Seq: np.ndarray, stats: dict) -> np.ndarray:
    """NaN -> fold-train median по каналу, затем channel z (train mean/std)."""
    S = np.asarray(Seq, dtype=np.float32)
    med = stats["median"].astype(np.float32)[None, None, :]
    mu = stats["mean"].astype(np.float32)[None, None, :]
    sd = stats["std"].astype(np.float32)[None, None, :]
    X = np.where(np.isfinite(S), S, med)
    return ((X - mu) / sd).astype(np.float32)


def _agg_stats(A: np.ndarray, sel) -> dict:
    """Per-column (медиана, mean, std) по финитным значениям train-строк (2-D)."""
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2:
        raise ValueError(f"_agg_stats: ожидается [N,F], got {A.shape}")
    N, F = A.shape
    m = np.zeros(N, dtype=bool)
    m[np.asarray(sel, dtype=np.int64).ravel()] = True
    sub = A[m]
    median = np.zeros(F, dtype=np.float64)
    mean = np.zeros(F, dtype=np.float64)
    std = np.ones(F, dtype=np.float64)
    fin = np.isfinite(sub)
    for j in range(int(F)):
        vals = sub[:, j][fin[:, j]]
        if vals.size == 0:
            continue
        median[j] = float(np.median(vals))
        mean[j] = float(np.mean(vals))
        sd = float(np.std(vals))
        if not (sd > 0.0):
            sd = 1.0
        std[j] = sd
    return {"median": median, "mean": mean, "std": std}


def _apply_impute_z2(A: np.ndarray, stats: dict) -> np.ndarray:
    """NaN -> fold-train median по колонке, затем column z (train mean/std)."""
    A = np.asarray(A, dtype=np.float32)
    med = stats["median"].astype(np.float32)[None, :]
    mu = stats["mean"].astype(np.float32)[None, :]
    sd = stats["std"].astype(np.float32)[None, :]
    X = np.where(np.isfinite(A), A, med)
    return ((X - mu) / sd).astype(np.float32)


# ---------------------------------------------------------------------------
# slot-группировка (детерминированные хелперы, без RNG)
# ---------------------------------------------------------------------------

def _slot_starts_ends(slots: np.ndarray) -> tuple:
    """Стабильная сортировка слотов + границы: (order, inv_order, starts, ends).

    ``order`` — перестановка строк (слоты по возрастанию), ``inv_order`` —
    обратная перестановка; ``starts``/``ends`` — границы слотов в сортированном
    пространстве (len = n_slots + 1 / индексы вида ``r_[...]``).
    """
    s = np.asarray(slots, dtype=np.int64)
    n = len(s)
    if n == 0:
        return (np.empty(0, np.int64), np.empty(0, np.int64),
                np.empty(0, np.int64), np.empty(0, np.int64))
    order = np.argsort(s, kind="stable")
    srt = s[order]
    starts = np.flatnonzero(np.r_[True, srt[1:] != srt[:-1], True])
    ends = np.r_[starts[1:], n]
    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n)
    return order, inv, starts, ends


def _slot_pred_batches(pr_rows: np.ndarray, slot_of_pr, batch_rows: int
                       ) -> list[np.ndarray]:
    """Predict-батчи из целых слот-блоков (rows локальные, ≤ batch_rows).

    ``pr_rows`` — локальные индексы predict-строк; ``slot_of_pr`` — их слоты
    (та же длина) ИЛИ None: тогда батчи фиксированного размера (резервный режим
    «весь батч = один слот»).  Возвращает список строковых массивов, каждый из
    которых сортирован по слоту и содержит только целые слоты.
    """
    n = len(pr_rows)
    if slot_of_pr is None:
        return [pr_rows[s:s + int(batch_rows)] for s in range(0, n, int(batch_rows))]
    slots = np.asarray(slot_of_pr, dtype=np.int64)[pr_rows]
    order = np.argsort(slots, kind="stable")
    srt = slots[order]
    bounds = np.flatnonzero(np.r_[True, srt[1:] != srt[:-1], True])
    out: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    for t in range(len(bounds) - 1):
        seg = order[bounds[t]:bounds[t + 1]]
        if cur and len(cur) + len(seg) > int(batch_rows):
            out.append(np.concatenate(cur))
            cur = []
        cur.append(seg)
    if cur:
        out.append(np.concatenate(cur))
    return out


def _to(dev, a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev)


# ---------------------------------------------------------------------------
# xLSTM-подобный encoder (матричная память + нормировочный вектор, гейты i/f/o)
# ---------------------------------------------------------------------------

class XLstmEncoder(nn.Module):
    """млLSTM-подобный блок: rank-1 матричная память C + нормировочный вектор n.

    Линейная развёртка по ``L`` (explicit-math, детерминированная).  Гейты
    i/f/o — скалярные на sample (канонический млLSTM: память общая для строк):
      i_t = s(W_i x_t + U_i h_{t-1}), f_t = s(W_f x_t + U_f h_{t-1}),
      o_t = s(W_o x_t + U_o h_{t-1}), v_t = tanh(W_v x_t),
      k_t = W_k x_t, q_t = W_q x_t,
      C_t = f_t·C_{t-1} + i_t·(v_t ⊗ k_t),
      n_t = f_t·n_{t-1} + i_t·k_t,
      h_t = o_t·tanh( (C_t q_t) / max{|n_t^T q_t|, 1} ).
    Возвращает последний ``h``.

    **Стабильность (фикс 2026-12-25, найден на реальных данных):** знаменатель
    ``n_t^T q_t + eps`` с eps=1e-6 на реальных данных (в отличие от синтетики)
    давал градиент ``≈1/x`` -> NaN на первом же backward -> предсказания-пустышки.
    Канон млLSTM (xLSTM, Beck et al.) нормализует ``max{|n^T q|, 1}`` —
    ограниченное h и устойчивый backward.  ``eps`` больше не участвует в делении.
    """

    def __init__(self, d: int, d_k: int = XLSTM_K, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.d_k = int(d_k)
        self.eps = float(eps)
        self.wi = nn.Linear(self.d, 1)
        self.ui = nn.Linear(self.d, 1)
        self.wf = nn.Linear(self.d, 1)
        self.uf = nn.Linear(self.d, 1)
        self.wo = nn.Linear(self.d, 1)
        self.uo = nn.Linear(self.d, 1)
        self.wv = nn.Linear(self.d, self.d)
        self.wk = nn.Linear(self.d, self.d_k)
        self.wq = nn.Linear(self.d, self.d_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` [B, L, d] -> [B, d] (последний скрытый)."""
        B, L, _ = x.shape
        dev, dt = x.device, x.dtype
        C = torch.zeros(B, self.d, self.d_k, device=dev, dtype=dt)
        n = torch.zeros(B, self.d_k, device=dev, dtype=dt)
        h = torch.zeros(B, self.d, device=dev, dtype=dt)
        for t in range(L):
            xt = x[:, t]
            i = torch.sigmoid(self.wi(xt) + self.ui(h))
            f = torch.sigmoid(self.wf(xt) + self.uf(h))
            o = torch.sigmoid(self.wo(xt) + self.uo(h))
            v = torch.tanh(self.wv(xt))
            k = self.wk(xt)
            q = self.wq(xt)
            C = f[:, :, None] * C + i[:, :, None] * (v[:, :, None] * k[:, None, :])
            n = f * n + i * k
            denom = (n * q).sum(dim=-1, keepdim=True)
            hh = (C @ q.unsqueeze(-1)).squeeze(-1) \
                / torch.clamp_min(denom.abs(), 1.0)
            h = o * torch.tanh(hh)
        return h


# ---------------------------------------------------------------------------
# Mamba-подобный encoder (selective SSM, ZOH-развёртка)
# ---------------------------------------------------------------------------

class MambaEncoder(nn.Module):
    """Selective SSM-блок в дискретном виде (развёртка по L, без fused-кернелов).

      Δ_t = softplus(W_Δ x_t)            (>= 0)
      A   = -exp(a_log)                  (отрицательная, learnable base)
      Ā_t = exp(A · Δ_t)                 (ZOH-дискретизация, ∈ (0,1] — декай)
      B_t = W_B x_t  [B, d_n],  C_t = W_C x_t  [B, d_n],
      u_t = W_u x_t  [B, d],
      h_t = Ā_t[:, :, None] * h_{t-1} + B_t[:, None, :] * u_t[:, :, None],
      y_t = (h_t @ C_t[:, :, None]).squeeze(-1) + D ∘ u_t.
    Возвращает последнюю ``y_t`` (контрактная формула AMEND-5: h_t =
    (A·Δ_t)·h_{t-1} + B_t·u_t, y_t = C_t·h_t + D·u_t).

    **Стабильность (фикс 2026-12-25, найден на реальных данных):** прежний
    forward-Euler ``Ā = A·Δ_t`` (A<0, Δ≥0) даёт ``Ā ≤ 0`` — знаки чередуются, а
    при росте ``a_log`` ``|Ā|`` превосходит 1 → экспоненциальный взрыв за L=120
    (NaN).  Канон Mamba (Gu et al.) — **ZOH**: ``Ā = exp(A·Δ_t) ∈ (0,1]``,
    устойчивый декай без осцилляций (устойчивость, а не редактирование формулы
    AMEND-5 — по сути та же дискретизация в непрерывном виде).
    """

    def __init__(self, d: int, d_n: int = MAMBA_N):
        super().__init__()
        self.d = int(d)
        self.d_n = int(d_n)
        self.u = nn.Linear(self.d, self.d)
        self.du = nn.Linear(self.d, self.d)
        self.b = nn.Linear(self.d, self.d_n)
        self.c = nn.Linear(self.d, self.d_n)
        self.a_log = nn.Parameter(torch.zeros(self.d))
        nn.init.constant_(self.a_log, -1.0)      # A = -e^-1 ≈ -0.368 (стабильно)
        nn.init.constant_(self.du.bias, 1.0)     # Δ ≈ softplus(1) ≈ 1.31 старт
        self.dd = nn.Parameter(torch.zeros(self.d))   # D (skip)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` [B, L, d] -> [B, d] (последняя y)."""
        B, L, _ = x.shape
        dev, dt = x.device, x.dtype
        A = -torch.exp(self.a_log)                       # [d] negative
        h = torch.zeros(B, self.d, self.d_n, device=dev, dtype=dt)
        y = torch.zeros(B, self.d, device=dev, dtype=dt)
        for t in range(L):
            xt = x[:, t]
            delta = F.softplus(self.du(xt))              # [B, d]
            A_bar = torch.exp(A[None, :] * delta)        # [B, d] ZOH ∈ (0,1]
            Bt = self.b(xt)                              # [B, d_n]
            Ct = self.c(xt)                              # [B, d_n]
            u = self.u(xt)                               # [B, d]
            h = A_bar[:, :, None] * h + Bt[:, None, :] * u[:, :, None]
            y = (h @ Ct[:, :, None]).squeeze(-1) + self.dd[None, :] * u
        return y


# ---------------------------------------------------------------------------
# Cross-sectional attention (per-slot, names + market token, self-excluded)
# ---------------------------------------------------------------------------

class SeqCrossAttn(nn.Module):
    """Само-исключающее кросс-секционное внимание по именам слота + market token.

    ``E`` [M, d] — эмбеддинги строк слота-непрерывного блока (порядок строк
    внутри слота не важен); ``starts``/``ends`` — границы слотов (len G+1).
    Для каждого слота: маркет-токен = ew-вектор (среднее эмбеддингов имён слота),
    токены = [имена..., mkt]; маска аддитивная: имена не видят себя (self-excluded),
    pad-имён нет (плоские валидные ячейки), слоты не смешиваются.  Chunked
    (``ATTN_CHUNK`` слотов за раз), explicit-math (matmul + softmax).

    **Стабильность (фикс 2026-12-25, найден на реальных данных):** прежняя
    реализация паддила каждый слот до ``maxn`` имён чанка; строки-заглушки
    (у слота имён < maxn) уходили в softmax со всем ``-inf`` → ``softmax(all -inf)
    = NaN`` в forward/backward даже при финитном ``out`` (заглушки не копируются,
    но автоград всё равно считает NaN) → пустые предсказания на реальных данных.
    Теперь в softmax попадают только ВАЛИДНЫЕ ячейки (block-diag по слотам) —
    NaN исключён; семантика v1 (имена+market, self-excluded, слоты раздельно)
    не меняется.
    """

    def __init__(self, d: int, chunk: int = ATTN_CHUNK):
        super().__init__()
        self.d = int(d)
        self.q = nn.Linear(self.d, self.d)
        self.k = nn.Linear(self.d, self.d)
        self.v = nn.Linear(self.d, self.d)
        self.scale = float(self.d) ** -0.5
        self.chunk = int(chunk)

    def forward(self, E: torch.Tensor, starts: np.ndarray,
                ends: np.ndarray) -> torch.Tensor:
        dev, dt = E.device, E.dtype
        M, d = E.shape
        n_slots = len(starts) - 1
        if n_slots < 1:
            raise ValueError(
                f"SeqCrossAttn: нужно >= 1 слота (starts len {len(starts)})")
        out = torch.empty_like(E)
        s0 = 0
        while s0 < n_slots:
            s1 = min(n_slots, s0 + self.chunk)
            a = int(starts[s0])
            b = int(ends[s1 - 1])
            sub = starts[s0:s1 + 1].astype(np.int64) - a   # локальные границы
            ns_ = len(sub) - 1
            sizes = (sub[1:] - sub[:-1]).astype(np.int64)
            maxn = int(sizes.max())
            if maxn < 1:
                raise ValueError("SeqCrossAttn: пустой слот в блоке")
            idx = torch.full((ns_, maxn), -1, dtype=torch.long, device=dev)
            for t in range(ns_):
                ss, ee = int(sub[t]), int(sub[t + 1])
                if ee - ss > 0:
                    idx[t, :ee - ss] = torch.arange(ss, ee, device=dev)
            valid = idx >= 0
            m = idx.clamp(min=0)                            # [ns_, maxn]
            cell_local = m[valid]                           # [V] (локальные строки)
            slot_ids = (torch.arange(ns_, device=dev)[:, None]
                        .expand(ns_, maxn))[valid]          # [V]
            V = int(valid.sum().item())
            if V == 0:
                raise ValueError("SeqCrossAttn: 0 валидных ячеек в блоке")
            Eblk = E[a:b]
            Qc = self.q(Eblk[cell_local])                    # [V, d]
            Kc = self.k(Eblk[cell_local])
            Vc = self.v(Eblk[cell_local])
            cnts = torch.bincount(slot_ids,
                                  minlength=int(ns_)).to(dt)  # [ns_]
            sumE = Eblk[cell_local].new_zeros((int(ns_), d))
            sumE.index_add_(0, slot_ids, Eblk[cell_local])
            mkt_emb = sumE / cnts.clamp(min=1)[:, None]     # [ns_, d]
            Qm = self.q(mkt_emb)
            Km = self.k(mkt_emb)
            Vm = self.v(mkt_emb)
            Qall = torch.cat([Qc, Qm], dim=0)               # [V+ns_, d]
            Kall = torch.cat([Kc, Km], dim=0)
            Vall = torch.cat([Vc, Vm], dim=0)
            tok_slot = torch.cat([slot_ids,
                                  torch.arange(int(ns_), device=dev)])
            logits = Qall @ Kall.t() * self.scale           # [T, T]
            t = logits.shape[0]
            same = (tok_slot[:, None] == tok_slot[None, :])
            mask = torch.zeros_like(logits)
            mask = mask.masked_fill(~same, float("-inf"))
            # self-excluded: имя не видит само себя (market self разрешён — как v1)
            eye = torch.eye(V, dtype=torch.bool, device=dev)
            mask[:V, :V] = mask[:V, :V].masked_fill(eye, float("-inf"))
            attn = torch.softmax(logits + mask, dim=-1)
            ctx = attn @ Vall                               # [T, d]
            out_loc = cell_local                            # [V]
            out[a:b].index_copy_(0, out_loc, ctx[:V])
            s0 = s1
        return out


# ---------------------------------------------------------------------------
# sequence-ранкер: encoder + cross-attn + rank-голова
# ---------------------------------------------------------------------------

class SeqRankNet(nn.Module):
    """``proj`` (C -> d) -> ``encoder`` ([B,L,d] -> [B,d]) -> cross-attn -> head."""

    def __init__(self, n_channels: int, encoder: nn.Module, d: int,
                 chunk: int = ATTN_CHUNK):
        super().__init__()
        self.d = int(d)
        self.proj = nn.Linear(int(n_channels), self.d)
        self.encoder = encoder
        self.attn = SeqCrossAttn(self.d, chunk=int(chunk))
        self.head = nn.Linear(2 * self.d, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` [B, L, C] -> [B, d] (последовательное кодирование строки)."""
        return self.encoder(self.proj(x))

    def slot_score(self, E: torch.Tensor, order: np.ndarray, inv_order: np.ndarray,
                   starts: np.ndarray, ends: np.ndarray) -> torch.Tensor:
        """Кросс-секционный скор [B]: контекст по слотам + market token + head."""
        o = _to(E.device, order)
        io = _to(E.device, inv_order)
        E_perm = E[o]
        ctx_perm = self.attn(E_perm, starts, ends)
        ctx = ctx_perm[io]
        return self.head(torch.cat([E, ctx], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# детерминированный seed-fit sequence-модели (фикс. эпохи, без раннего стопа)
# ---------------------------------------------------------------------------

def _fit_seq_seed(factory: Callable[[], nn.Module], Xa: np.ndarray,
                  Xp: np.ndarray, tr_fr: np.ndarray, pr_rows: np.ndarray,
                  slot_of: np.ndarray, slot_of_pr, y_rank: np.ndarray,
                  seed: int, dev: str, hp: dict) -> np.ndarray:
    """Один сид: фикс. эпоф, seeded slot-батчи, pairwise-CE; предсказание на pr.

    ``Xa`` — imputed+z train-тензор [N,L,C]; ``Xp`` — imputed+z predict [P,L,C];
    ``tr_fr`` — finite-rank строки train (индексы в Xa); ``pr_rows`` — arange(P).
    Возвращает float64-предсказание на predict-строках (локальные индексы).
    """
    lr = float(hp["lr"])
    epochs = int(hp["epochs"])
    t_rank = torch.from_numpy(y_rank).to(dev)
    with deterministic_torch(int(seed)):
        net = factory().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=SEQ_WD)
        for ep in range(epochs):
            rng = np.random.default_rng(int(seed) * 100_003 + int(ep))
            blocks = _epoch_blocks(tr_fr, slot_of, rng)
            net.train()
            for rows, pairs in _slot_batches(blocks, SEQ_BATCH):
                xb = torch.from_numpy(
                    np.ascontiguousarray(Xa[rows])).to(dev)
                order, invp, starts, ends = _slot_starts_ends(slot_of[rows])
                E = net.encode(xb)
                logits = net.slot_score(E, order, invp, starts, ends)
                loss = _rank_pairwise_loss(logits, pairs, rows, t_rank)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), SEQ_GRAD_CLIP)
                opt.step()
    net.eval()
    pred = np.full(len(pr_rows), np.nan, dtype=np.float64)
    with torch.no_grad():
        for rws in _slot_pred_batches(pr_rows, slot_of_pr, PRD_BATCH):
            xb = torch.from_numpy(
                np.ascontiguousarray(Xp[rws])).to(dev)
            if slot_of_pr is None:
                order = np.arange(len(rws), dtype=np.int64)
                invp = order.copy()
                starts = np.array([0], dtype=np.int64)
                ends = np.array([len(rws)], dtype=np.int64)
            else:
                order, invp, starts, ends = _slot_starts_ends(slot_of_pr[rws])
            E = net.encode(xb)
            logits = net.slot_score(E, order, invp, starts, ends)
            pred[rws] = logits.float().cpu().numpy()
    return pred


# ---------------------------------------------------------------------------
# общий fit/predict для xLSTM/Mamba
# ---------------------------------------------------------------------------

def _fit_predict_seq(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp, *, name: str,
                     seeds: Sequence[int], device: str,
                     slot_of_pr=None) -> tuple:
    """Общий путь xLSTM/Mamba: impute+z внутри, 5-сидовый seed-ансамбль, mean.

    Returns ``(pred, meta)``; meta — {hp, backbone, device, seeds, n_train,
    per_seed, channels, L, transform}.
    """
    dev = torch_device(device)                 # fail-fast ('gpu' -> 'cuda')
    Sa = np.asarray(Seq_tr, dtype=np.float32)
    if Sa.ndim != 3:
        raise ValueError(
            f"fit_predict_{name}_rank: Seq_tr должен быть [N,L,C], got {Sa.shape}")
    Sp = np.asarray(Seq_pr, dtype=np.float32)
    if Sp.ndim != 3 or Sp.shape[1:] != Sa.shape[1:]:
        raise ValueError(
            f"fit_predict_{name}_rank: Seq_pr {Sp.shape} не согласуется с "
            f"Seq_tr {Sa.shape} (нужно [P,L,C] с тем же L×C)")
    y_rank = np.asarray(y_rank_tr, dtype=np.float64)
    slot_of = np.asarray(slot_of_tr, dtype=np.int64)
    if len(Sa) != len(y_rank) or len(Sa) != len(slot_of):
        raise ValueError(
            f"fit_predict_{name}_rank: dim mismatch Seq_tr/y_rank/slot "
            f"({len(Sa)} vs {len(y_rank)} vs {len(slot_of)})")
    tr_fr = np.flatnonzero(np.isfinite(y_rank))
    if len(tr_fr) < MIN_TRAIN_MLP:
        raise ValueError(
            f"fit_predict_{name}_rank: слишком мало финитных train-строк "
            f"({len(tr_fr)} < {MIN_TRAIN_MLP})")
    slot_of_pr_arr = None
    if slot_of_pr is not None:
        slot_of_pr_arr = np.asarray(slot_of_pr, dtype=np.int64)
        if len(slot_of_pr_arr) != len(Sp):
            raise ValueError(
                f"fit_predict_{name}_rank: slot_of_pr длина "
                f"{len(slot_of_pr_arr)} != Seq_pr {len(Sp)}")

    stats = _seq_stats(Sa, tr_fr)
    Xa = _apply_impute_z(Sa, stats)
    Xp = _apply_impute_z(Sp, stats)
    pr_rows = np.arange(len(Sp))
    n_channels = int(Sa.shape[2])
    d = int(hp["d"])
    epochs = int(hp["epochs"])
    lr = float(hp["lr"])

    def factory() -> nn.Module:
        if name == "xlstm":
            enc = XLstmEncoder(d, d_k=int(hp.get("k", XLSTM_K)))
        elif name == "mamba":
            enc = MambaEncoder(d, d_n=int(hp.get("n", MAMBA_N)))
        else:
            raise ValueError(f"unknown backbone {name!r}")
        return SeqRankNet(n_channels, enc, d)

    acc = np.zeros(len(Sp), dtype=np.float64)
    metas = []
    for sd in seeds:
        p = _fit_seq_seed(factory, Xa, Xp, tr_fr, pr_rows, slot_of,
                          slot_of_pr_arr, y_rank, int(sd), dev, hp)
        metas.append({"seed": int(sd), "n_epochs": epochs,
                      "lr": lr, "d": d, "n_train": int(len(tr_fr))})
        acc += p
    pred = acc / len(seeds)
    meta = {
        "hp": dict(hp),
        "backbone": name,
        "device": str(dev),
        "seeds": tuple(int(s) for s in seeds),
        "n_train": int(len(tr_fr)),
        "channels": int(n_channels),
        "L": int(Sa.shape[1]),
        "transform": "impute fold-train median + channel z (path sequence)",
        "per_seed": metas,
    }
    return pred, meta


def fit_predict_xlstm_rank(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp, *,
                           seeds: Sequence[int] = SEEDS_MLP,
                           device: str = "gpu",
                           slot_of_pr=None) -> tuple:
    """xLSTM sequence-ранкер: 5 сидов ``SEEDS_MLP``, mean-предсказание на pr.

    Детерминированный (fp32, explicit-math, ``deterministic_torch`` на каждый
    сид), GPU fail-fast.  impute/standardize внутри.  ``slot_of_pr`` — необязательный
    прогноз-слоты для честной per-slot cross-секции на predict (см. docstring модуля).

    Returns ``(pred, meta)``: pred float64 [P], meta — инфо фита.
    """
    return _fit_predict_seq(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp,
                            name="xlstm", seeds=seeds, device=device,
                            slot_of_pr=slot_of_pr)


def fit_predict_mamba_rank(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp, *,
                           seeds: Sequence[int] = SEEDS_MLP,
                           device: str = "gpu",
                           slot_of_pr=None) -> tuple:
    """Mamba sequence-ранкер: 5 сидов ``SEEDS_MLP``, mean-предсказание на pr.

    Та же обвязка, что ``fit_predict_xlstm_rank``, backbone — MambaEncoder.

    Returns ``(pred, meta)``.
    """
    return _fit_predict_seq(Seq_tr, y_rank_tr, slot_of_tr, Seq_pr, hp,
                            name="mamba", seeds=seeds, device=device,
                            slot_of_pr=slot_of_pr)


# ---------------------------------------------------------------------------
# вложенный выбор hp (xLSTM/Mamba) — ПРОТОКОЛ AMEND-4 п.3
# ---------------------------------------------------------------------------

def _select_seq_hyperparams(Seq, y_rank, slot_of, tr, val, *, name: str,
                            device: str, grid, seed: int) -> tuple:
    """Вложенный выбор hp на train-части (80/20 purged по T, слоты).

    ``val`` валидируется, но НЕ используется (протокол).  Критерий — внутренний
    перслот-ранговый IC (``slot_rank_ic``, min_names=MIN_NAMES); на predict
    передаётся ``slot_of[iev]`` (честная per-slot cross-секция на срезе).

    Returns ``(hp, rep)`` — hp {d, lr, epochs}; rep {method, grid, inner_ic,
    best_ic, n_folds, n_candidates, split, purge/embargo, device, seed}.
    """
    if name == "xlstm":
        grid_ = DEFAULT_XLSTM_GRID if grid is None else grid
        need = ("d", "lr", "epochs")
    elif name == "mamba":
        grid_ = DEFAULT_MAMBA_GRID if grid is None else grid
        need = ("d", "lr", "epochs")
    else:
        raise ValueError(f"unknown backbone {name!r}")
    for k in need:
        if k not in grid_:
            raise ValueError(f"select_{name}_hyperparams: в grid нет ключа {k!r}")
    _as_mask(val, len(Seq))
    itr, iev = inner_purged_split(slot_of, tr)
    Str = np.asarray(Seq, dtype=np.float32)[itr]
    ytr = np.asarray(y_rank, dtype=np.float64)[itr]
    slt = np.asarray(slot_of, dtype=np.int64)[itr]
    Sev = np.asarray(Seq, dtype=np.float32)[iev]
    yev = np.asarray(y_rank, dtype=np.float64)[iev]
    slev = np.asarray(slot_of, dtype=np.int64)[iev]

    candidates = [dict(zip(grid_.keys(), vals))
                  for vals in itertools.product(*grid_.values())]
    inner_ic: dict[str, float] = {}
    for c in candidates:
        pred, _ = _fit_predict_seq(
            Str, ytr, slt, Sev, dict(c), name=name, seeds=(int(seed),),
            device=device, slot_of_pr=slev)
        try:
            inner_ic[_cand_key(c)] = round(
                slot_rank_ic(pred, yev, slev, min_names=MIN_NAMES), 4)
        except ValueError:
            inner_ic[_cand_key(c)] = -float("inf")
    best = max(candidates, key=lambda c: inner_ic[_cand_key(c)])
    best_ic = inner_ic[_cand_key(best)]
    if not np.isfinite(best_ic):
        raise ValueError(
            f"select_{name}_hyperparams: ни один кандидат не дал финитного IC "
            "(слишком мало данных / embargo выхолостил eval)")
    hp = {
        "d": int(best["d"]),
        "lr": float(best["lr"]),
        "epochs": int(best["epochs"]),
    }
    rep = {
        "method": name,
        "grid": {k: list(v) for k, v in grid_.items()},
        "inner_ic": inner_ic,
        "best_ic": float(best_ic),
        "n_folds": 1,
        "n_candidates": int(len(candidates)),
        "split": "80/20 chrono slots + purge/embargo",
        "purge_slots": int(INNER_PURGE_SLOTS),
        "embargo_slots": int(INNER_EMBARGO_SLOTS),
        "device": str(device),
        "seed": int(seed),
    }
    return hp, rep


def select_xlstm_hyperparams(Seq_tr, y_rank, slot_of, tr, val, *,
                             device: str = "gpu", grid: dict | None = None,
                             seed: int = 20261225) -> tuple:
    """Вложенный выбор hp xLSTM (см. ``_select_seq_hyperparams``). Returns (hp, rep)."""
    return _select_seq_hyperparams(
        Seq_tr, y_rank, slot_of, tr, val, name="xlstm", device=device,
        grid=grid, seed=seed)


def select_mamba_hyperparams(Seq_tr, y_rank, slot_of, tr, val, *,
                             device: str = "gpu", grid: dict | None = None,
                             seed: int = 20261225) -> tuple:
    """Вложенный выбор hp Mamba (см. ``_select_seq_hyperparams``). Returns (hp, rep)."""
    return _select_seq_hyperparams(
        Seq_tr, y_rank, slot_of, tr, val, name="mamba", device=device,
        grid=grid, seed=seed)


# ---------------------------------------------------------------------------
# агрегатный путь «120 → агрегаты» (таблица mean/std/skew -> rank-MLP)
# ---------------------------------------------------------------------------

def fit_predict_aggregate_rank(Agg_tr, y_rank_tr, slot_of_tr, Agg_pr, hp, *,
                               seeds: Sequence[int] = SEEDS_MLP,
                               device: str = "gpu") -> tuple:
    """Табличный rank-MLP на агрегатах (не sequence): impute+z внутри.

    Оборачивает детерминированный ``surge_model.fit_predict_mlp_rank`` на
    imputed+z ``[N, C*3]`` агрегатах (абляция «120→агрегаты», AMEND-5 п.4).
    GPU fail-fast наследуется от обёртки (``torch_device``).

    Returns ``(pred, meta)``.
    """
    At = np.asarray(Agg_tr, dtype=np.float32)
    if At.ndim != 2:
        raise ValueError(
            f"fit_predict_aggregate_rank: Agg_tr должен быть [N,F], got {At.shape}")
    Ap = np.asarray(Agg_pr, dtype=np.float32)
    if Ap.ndim != 2 or Ap.shape[1] != At.shape[1]:
        raise ValueError(
            f"fit_predict_aggregate_rank: Agg_pr {Ap.shape} != Agg_tr {At.shape}"
            " (нужно [P, C*3])")
    y_rank = np.asarray(y_rank_tr, dtype=np.float64)
    if len(At) != len(y_rank):
        raise ValueError("fit_predict_aggregate_rank: dim mismatch Agg_tr/y_rank")
    tr_fr = np.flatnonzero(np.isfinite(y_rank))
    if len(tr_fr) < MIN_TRAIN_MLP:
        raise ValueError(
            f"fit_predict_aggregate_rank: слишком мало финитных train-строк "
            f"({len(tr_fr)} < {MIN_TRAIN_MLP})")
    stats = _agg_stats(At, tr_fr)
    Za = _apply_impute_z2(At, stats)
    Zp = _apply_impute_z2(Ap, stats)
    pred, meta = fit_predict_mlp_rank(
        Za, y_rank_tr, slot_of_tr, Zp, hp, seeds=seeds, device=device)
    meta = dict(meta)
    meta["input"] = "aggregate-sequence (mean/std/skew, C*3)"
    meta["transform"] = "impute fold-train median + channel z (path aggregate)"
    return pred, meta


def select_aggregate_hyperparams(Agg, y_rank, slot_of, tr, val, *,
                                 device: str = "gpu", grid: dict | None = None,
                                 seed: int = 20261225) -> tuple:
    """Вложенный выбор hp агрегатного rank-MLP (обёртка над select_mlp_hyperparams).

    impute+z агрегатов по train-строкам ``tr``; ``val`` валидируется, но не
    используется (протокол).  Returns ``(hp, rep)`` — hp из MLP-грида.
    """
    _as_mask(val, len(Agg))
    stats = _agg_stats(Agg, tr)
    Z = _apply_impute_z2(Agg, stats)
    hp, rep = select_mlp_hyperparams(
        Z, y_rank, slot_of, tr, val, device=device, grid=grid, seed=seed)
    rep = dict(rep)
    rep["method"] = "aggregate-mlp"
    rep["seed"] = int(seed)
    rep["input"] = "aggregate-sequence (mean/std/skew, C*3)"
    return hp, rep


__all__ = [
    "SEEDS_MLP", "XLSTM_K", "MAMBA_N", "SEQ_BATCH", "PRD_BATCH", "ATTN_CHUNK",
    "DEFAULT_XLSTM_GRID", "DEFAULT_MAMBA_GRID",
    "XLSTM_DEFAULT_HP", "MAMBA_DEFAULT_HP", "AGG_DEFAULT_HP",
    "aggregate_sequence",
    "XLstmEncoder", "MambaEncoder", "SeqCrossAttn", "SeqRankNet",
    "fit_predict_xlstm_rank", "select_xlstm_hyperparams",
    "fit_predict_mamba_rank", "select_mamba_hyperparams",
    "fit_predict_aggregate_rank", "select_aggregate_hyperparams",
]
