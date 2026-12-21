"""N1 — MLP multitask для HARVESTER-1H (PLAN-20261220t, H2, pre-reg T-20261220-69).

Волна H2: OOF-скор N1 (5 сидов, bf16 AMP) по train+val на тех же purged-фолдах,
EV_gross на судье v2.  Архитектура:

* shared trunk MLP: 37..F фич -> 512 -> 256 (2 скрытых слоя, ReLU);
* 4 головы:
  1. ``rank`` — перекрёстный ранг: **pairwise binary CE** по слоку (зафиксировано
     для ``--model n1``) ИЛИ дифференцируемый **soft top-k CE** (абляция
     ``--model softTopK``: та же сеть, rank-голова = CE предсказанного slot-softmax
     на uniform-top-k target по ``rank_pct``);
  2. ``barrier`` — 3-класс {SL, timeout, TP} (``barrier_outcome_*``: -1/0/1 -> 0/1/2);
  3. ``magnitude`` — бинарный (``magnitude_*``; в df-h1, опционально);
  4. ``meta`` — бинарный (``meta_*`` / ``meta_ok``).

Протокол: **фикс. число эпоф (БЕЗ раннего стопа по eval — OOF честный)**, shuffled
slot-выровненные батчи с фикс. сидом (numpy rng seed*100_003+epoch), bf16 AMP,
детерминизм (``deterministic_torch``), 5 сидов усредняются (score = mean rank-logit).

Таргеты резолвятся по ``target_names.json`` датасета (df-d2 И df-h1), хардкода
конкретных 37 фич нет (``feature_names.json``/``TARGET_NAMES`` по соглашению df-h1:
ret_net_h1/h4/h8/h24, rank_pct_h4/h8/h24, barrier_outcome_8/24, tp_before_sl_8,
magnitude_8, meta_8).  ``test`` >= 2025-04-24 не читается.

GPU обязательно (RULES 6): cuda_guard fail-fast; device='cpu' только явно.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nn_robot.models.tcn_v3 import _amp_ctx, cuda_available_torch, deterministic_torch

# ---------------------------------------------------------------------------
# frozen N1 hyper-parameters (pre-reg T-20261220-69; do not tune)
# ---------------------------------------------------------------------------

SEEDS_N1 = (7, 11, 15, 19, 23)      # 5 torch seeds, averaged ensemble
N1_HIDDEN = (512, 256)              # shared trunk (2 hidden layers)
N1_BATCH = 4096                     # target rows per batch (slot-aligned, <= cap)
N1_EPOCHS = 8                       # fixed epochs (no early stop -> honest OOF)
N1_LR = 1e-3
N1_WD = 1e-5
RANK_W = 1.0                        # rank-head loss weight
BAR_W = 0.5                         # barrier-head weight
MAG_W = 0.3                         # magnitude-head weight
META_W = 0.3                        # meta-head weight
N1_DEVICE = "cuda"


def torch_device(device: str) -> str:
    """Нормализация device-строки протокола: 'gpu'|'cuda' -> 'cuda' (fail-fast)."""
    d = str(device).strip().lower()
    if d == "cpu":
        return "cpu"
    if d in ("gpu", "cuda"):
        if not cuda_available_torch():
            raise RuntimeError(
                "N1: device='gpu' запрошен, но CUDA недоступна (RULES 6); "
                "тихий переход на CPU запрещён")
        return "cuda"
    raise ValueError(f"unknown N1 device {device!r} (use 'gpu' or 'cpu')")

SOFTTOP_K = 5                       # judge k (top-k target for softTopK head)
BARRIER_CLASSES = 3                 # {SL, timeout, TP} -> {0, 1, 2}

# df-h1 target-name conventions (fallbacks by preference)
_T_SPEC = {
    "rank": ("rank_pct_h8", "rank_pct_h4", "rank_pct_h24", "rank_pct"),
    "barrier": ("barrier_outcome_8", "barrier_outcome_24", "barrier_outcome"),
    "magnitude": ("magnitude_8", "magnitude_24", "magnitude"),
    "meta": ("meta_8", "meta_ok", "meta"),
    "tp": ("tp_before_sl_8", "tp_before_sl_24", "tp_before_sl"),
}


def resolve_target_spec(target_names) -> dict:
    """Резолв таргетов по доступным ``target_names`` (df-d2 / df-h1 совместимо).

    Returns ``{'rank': name, 'barrier': name, 'magnitude': name|None,
    'meta': name|None, 'tp': name|None}`` — первое из предпочтений, присутствующее
    в датасете; обязателен только ``rank``.
    """
    tns = set(target_names)
    spec: dict = {}
    for key, prefs in _T_SPEC.items():
        spec[key] = next((p for p in prefs if p in tns), None)
    if spec["rank"] is None:
        raise ValueError(
            f"N1: ни один rank-таргет не найден в {sorted(tns)}")
    return spec


def remap_barrier(y: np.ndarray) -> np.ndarray:
    """``barrier_outcome`` {-1=SL, 0=timeout, +1=TP} -> классы {0, 1, 2}."""
    y = np.asarray(y, dtype=np.float64)
    out = np.full_like(y, np.nan)
    m = np.isfinite(y)
    out[m] = np.where(y[m] < 0.0, 0.0, np.where(y[m] > 0.0, 2.0, 1.0))
    return out


def cuda_guard() -> None:
    """Fail-fast: N1 обязан работать на CUDA (RULES 6, без тихого CPU)."""
    if not cuda_available_torch():
        raise RuntimeError(
            "N1 MLP multitask requires CUDA (RULES 6); refusing a silent CPU "
            "fallback. device='cpu' допустим только явно (тесты/smoke).")


# ---------------------------------------------------------------------------
# architecture
# ---------------------------------------------------------------------------

class MLPMultitask(nn.Module):
    """Shared trunk + 4 heads (rank / barrier / magnitude / meta)."""

    def __init__(self, n_feat: int, hidden: tuple[int, int] = N1_HIDDEN,
                 barrier_classes: int = BARRIER_CLASSES,
                 with_magnitude: bool = True, with_meta: bool = True):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(n_feat, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        )
        self.rank = nn.Linear(hidden[1], 1)
        self.barrier = nn.Linear(hidden[1], barrier_classes)
        self.magnitude = nn.Linear(hidden[1], 1) if with_magnitude else None
        self.meta = nn.Linear(hidden[1], 1) if with_meta else None

    def forward(self, x):
        h = self.trunk(x)
        r = self.rank(h).squeeze(-1)
        b = self.barrier(h)
        mg = self.magnitude(h).squeeze(-1) if self.magnitude is not None else None
        mt = self.meta(h).squeeze(-1) if self.meta is not None else None
        return r, b, mg, mt


# ---------------------------------------------------------------------------
# batcher (slot-aligned, deterministic, seeded)
# ---------------------------------------------------------------------------

def _epoch_blocks(tr_fin: np.ndarray, slot_of: np.ndarray, rng) -> list[tuple]:
    """Слот-блоки одной эпофы: [(row_ids,), ...] в перемешанном порядке слотов.

    Внутри слота строки перетасованы rng (пары соседних существенны для
    pairwise-потеря).  Выбрасывает слоты с < 2 строками (нет пар).
    """
    st = np.asarray(slot_of, dtype=np.int64)[tr_fin]
    order = np.argsort(st, kind="stable")
    srt = st[order]
    bounds = np.flatnonzero(np.r_[True, srt[1:] != srt[:-1], True])
    rows_by_slot = tr_fin[order]
    n_slots = len(bounds) - 1
    perm = rng.permutation(n_slots)
    blocks: list[np.ndarray] = []
    for t in perm:
        a, b = int(bounds[t]), int(bounds[t + 1])
        blk = rows_by_slot[a:b]
        if len(blk) < 2:
            continue
        rng.shuffle(blk)
        blocks.append(blk)
    return blocks


def _slot_batches(blocks, batch_rows: int):
    """Слот-выровненные батчи: [(rows, pairs_or_none), ...].

    Батч = конкатенация целых слот-блоков до ``batch_rows``; блок никогда не
    режется (для pairwise ровно те же пары, для softTopK — весь слот в батче).
    Пары — соседние по убыванию ранга: [(hi_pos, lo_pos), ...] локальные индексы;
    нечётный хвост слота отбрасывается (без пары).
    """
    out = []
    cur_rows: list[np.ndarray] = []
    cur_pairs: list[tuple] = []
    cur_n = 0
    offset = 0

    def flush():
        nonlocal cur_rows, cur_pairs, cur_n, offset
        if not cur_rows:
            return
        rows = np.concatenate(cur_rows)
        pairs = np.asarray(cur_pairs, dtype=np.int64).reshape(-1, 2) \
            if cur_pairs else None
        out.append((rows, pairs))
        cur_rows, cur_pairs, cur_n, offset = [], [], 0, 0

    for blk in blocks:
        if cur_n and cur_n + len(blk) > batch_rows:
            flush()
        base = offset
        pairs_local = list(zip(range(base, base + len(blk) - 1, 2),
                               range(base + 1, base + len(blk), 2)))
        cur_rows.append(blk)
        cur_pairs.extend(pairs_local)
        cur_n += len(blk)
        offset += len(blk)
    flush()
    return out


# ---------------------------------------------------------------------------
# deterministic fit (fixed epochs; honest OOF)
# ---------------------------------------------------------------------------

def fit_seed(net_factory, Xa, tr_fr, pr_rows, y, slot_of, seed, device,
             n_epochs, batch_rows, lr, wd, rank_head, k, weights) -> np.ndarray:
    """Один сид: фикс. число эпоф, seeded shuffled batch, bf16 AMP; rank-score.

    Returns ``np.ndarray`` — rank-логit прогноз на ``pr_rows`` (не усреднено).
    """
    dev_name = torch_device(device)
    dev = torch.device(dev_name)
    y_rank = np.asarray(y["rank"], dtype=np.float64)
    y_bar = np.asarray(remap_barrier(y["barrier"]), dtype=np.float32) \
        if y.get("barrier") is not None else None
    y_mag = np.asarray(y["magnitude"], dtype=np.float32) if y.get("magnitude") is not None else None
    y_meta = np.asarray(y["meta"], dtype=np.float32) if y.get("meta") is not None else None

    t_rank = torch.from_numpy(y_rank).to(dev)
    t_bar = torch.from_numpy(y_bar).to(dev) if y_bar is not None else None
    t_mag = torch.from_numpy(y_mag).to(dev) if y_mag is not None else None
    t_meta = torch.from_numpy(y_meta).to(dev) if y_meta is not None else None

    with deterministic_torch(int(seed)):
        net = net_factory().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(wd))
        for ep in range(int(n_epochs)):
            rng = np.random.default_rng(int(seed) * 100_003 + int(ep))
            blocks = _epoch_blocks(tr_fr, slot_of, rng)
            net.train()
            for rows, pairs in _slot_batches(blocks, int(batch_rows)):
                xb = torch.from_numpy(np.ascontiguousarray(
                    Xa[rows])).to(dev)
                opt.zero_grad()
                with _amp_ctx(dev_name, True):
                    r, b, mg, mt = net(xb)
                    loss = _compute_loss(r, b, mg, mt, pairs, rows,
                                         t_rank, t_bar, t_mag, t_meta, devices=dev,
                                         rank_head=rank_head, k=int(k),
                                         weights=weights, slot_of=slot_of)

                loss.backward()
                opt.step()
    net.eval()
    pr = np.full(len(pr_rows), np.nan)
    bs = int(batch_rows)
    with torch.no_grad():
        for s in range(0, len(pr_rows), bs):
            rows = pr_rows[s:s + bs]
            xb = torch.from_numpy(np.ascontiguousarray(Xa[rows])).to(dev)
            with _amp_ctx(dev_name, True):
                r, _b, _mg, _mt = net(xb)
            pr[s:s + bs] = r.float().cpu().numpy()
    return pr


def _compute_loss(r, b, mg, mt, pairs, rows, t_rank, t_bar, t_mag, t_meta, *,
                  devices, rank_head, k, weights, slot_of):
    """Композитная multitask-потеря батча (autocast-контекст уже активен)."""
    RANK_W, BAR_W, MAG_W, META_W = (weights["rank"], weights["barrier"],
                                    weights["magnitude"], weights["meta"])
    loss = torch.zeros((), dtype=torch.float32, device=devices)
    if rank_head == "pairwise" and pairs is not None and len(pairs):
        i = pairs[:, 0]
        j = pairs[:, 1]
        # пары — соседние в перемешанном внутри-слотном порядке: ориентация по
        # ранку, чтобы награда шла в сторону «выше rank -> выше logit».
        li = r.float()[i]
        lj = r.float()[j]
        swap = t_rank[rows[i]] < t_rank[rows[j]]
        hi = torch.where(swap, lj, li)
        lo = torch.where(swap, li, lj)
        loss = loss + RANK_W * F.softplus(-(hi - lo)).mean()
    elif rank_head == "softtopk":
        # soft top-k CE по слотам батча: target = uniform top-k ранг_слота
        st = np.asarray(slot_of, dtype=np.int64)[rows]
        order = np.argsort(st, kind="stable")
        srt = st[order]
        bounds = np.flatnonzero(np.r_[True, srt[1:] != srt[:-1], True])
        n_ce = 0
        ce_sum = torch.zeros((), dtype=torch.float32, device=devices)
        for t in range(len(bounds) - 1):
            loc = order[bounds[t]:bounds[t + 1]]
            rk_slot = t_rank[rows[loc]]
            fin = torch.isfinite(rk_slot)
            if bool(fin.sum() < 2):
                continue
            l = r.float()[loc[np.asarray(fin.cpu())]]
            rks = rk_slot[fin]
            ks = min(int(k), int(fin.sum()))
            topk = torch.argsort(-rks, descending=False)[:ks]
            q = torch.zeros_like(l)
            q[topk] = 1.0 / ks
            ce_sum = ce_sum + -(q * F.log_softmax(l, dim=0)).sum()
            n_ce += 1
        if n_ce:
            loss = loss + RANK_W * (ce_sum / float(n_ce))
    if t_bar is not None:
        fin = torch.isfinite(t_bar[rows])
        if bool(fin.any()):
            loss = loss + BAR_W * F.cross_entropy(
                b.float()[fin], t_bar[rows][fin].long())
    if t_mag is not None:
        fin = torch.isfinite(t_mag[rows])
        if bool(fin.any()):
            loss = loss + MAG_W * F.binary_cross_entropy_with_logits(
                mg.float()[fin], t_mag[rows][fin])
    if t_meta is not None:
        fin = torch.isfinite(t_meta[rows])
        if bool(fin.any()):
            loss = loss + META_W * F.binary_cross_entropy_with_logits(
                mt.float()[fin], t_meta[rows][fin])
    return loss


def fit_predict_multitask(X, *, tr, pr, y, slot_of, seeds=SEEDS_N1,
                          device=N1_DEVICE, n_epochs=N1_EPOCHS,
                          batch_rows=N1_BATCH, lr=N1_LR, wd=N1_WD,
                          rank_head="pairwise", k=SOFTTOP_K,
                          weights: dict | None = None,
                          with_magnitude: bool = True,
                          with_meta: bool = True) -> tuple:
    """N1: детерминированный 5-сидовый ансамбль multitask-MLP, OOF rank-scores.

    Args:
        X: (N, F) float32 imputed+z-скоровые фичи (протокол cvm.fold_stats/impute).
        tr/pr: int64 строки train (с финитным rank) / predict.
        y: dict {'rank' (N,), 'barrier'|'magnitude'|'meta' (N,) с NaN}.
        slot_of: (N,) int64 slot id каждой строки (index['slot_row']).
        seeds: тапль 5 сидов (по умолчанию SEEDS_N1).
        device: 'cuda' (fail-fast) / 'cpu' (явно, тесты/smoke).
        rank_head: 'pairwise' (--model n1) | 'softtopk' (--model softTopK).
        weights: dict {'rank','barrier','magnitude','meta'} (дефолт заморозки).

    Returns ``(score_mean, metas)`` — mean rank-logit по сидам на ``pr`` и список
    мета-инфо seeds.
    """
    if str(device).strip().lower() in ("cuda", "gpu"):
        cuda_guard()
    Xa = np.asarray(X, dtype=np.float32)
    if Xa.ndim != 2:
        raise ValueError(f"N1: X must be 2-D, got {Xa.ndim}")
    tr_fr = np.asarray(tr, dtype=np.int64)
    tr_fr = tr_fr[np.isfinite(np.asarray(y["rank"], dtype=np.float64)[tr_fr])]
    pr_rows = np.asarray(pr, dtype=np.int64)
    slot_of = np.asarray(slot_of, dtype=np.int64)
    if len(tr_fr) < 64:
        raise ValueError(f"N1: too few finite-rank train rows ({len(tr_fr)})")
    w = dict(rank=RANK_W, barrier=BAR_W, magnitude=MAG_W, meta=META_W) \
        if weights is None else dict(weights)
    n_feat = Xa.shape[1]
    has_mag = y.get("magnitude") is not None and with_magnitude
    has_meta = y.get("meta") is not None and with_meta

    def factory():
        return MLPMultitask(n_feat, with_magnitude=has_mag, with_meta=has_meta)

    acc = np.zeros(len(pr_rows))
    metas = []
    for sd in seeds:
        p = fit_seed(factory, Xa, tr_fr, pr_rows, y, slot_of, int(sd), device,
                     n_epochs, batch_rows, lr, wd, rank_head, k, w)
        metas.append({"seed": int(sd), "epochs": int(n_epochs),
                      "n_train": int(len(tr_fr)), "rank_head": rank_head})
        acc += p
    return acc / len(seeds), metas


__all__ = [
    "SEEDS_N1", "N1_HIDDEN", "N1_BATCH", "N1_EPOCHS", "N1_LR", "N1_WD",
    "RANK_W", "BAR_W", "MAG_W", "META_W", "SOFTTOP_K", "BARRIER_CLASSES",
    "resolve_target_spec", "remap_barrier", "cuda_guard", "torch_device",
    "MLPMultitask", "fit_predict_multitask",
]
