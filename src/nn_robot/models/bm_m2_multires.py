"""B5 — M2 multi-resolution энкодер на `df-b1` (PLAN-20261221u, пре-рег T-20261221-76).

M2 = мульти-разрешенный энкодер, расширяющий вывод B4 (субчасовая ветка — основной сигнал:
no_subhour 18.4 → −1.5) до **трёх независимых временных ветвей** + аукционы + кросс-секция +
маркет-контекст.  Уточнение пре-рега (2026-12-23): в immutable ``df-b1`` нет сырого 1m-тензора
(манифест B2: hourly_seq (N,32,62) f16, subhour_5m (N,36,8) f32, subhour_15m (N,12,8) f32,
subhour_auc (N,4) f32, cross_section (N,31) f32); сырые 1m-бары на 153u недоступны (B2: 1m-лейк
покрывает 118 ⊂ 153).  ⇒ «1m-ветка» M2 реализуется **самым тонким доступным разрешением —
subhour_5m** (36×5m = 3-часовое окно), плюс subhour_15m + hourly-32 + auc + cross_section +
static/market-контекст.  Критерий (ΔEV к M0b ≥ +3 бп с CI) и базис (M0b H24/TP4 EVg 25.0) не меняются.

Архитектура (детерминированная: ручные GRU + Linear/активации, bf16 AMP):

* ветвь (a) **5m**: (B,36,8) → Linear(8→d) → ручной ``GruEncoder`` (L=36) → h5  (d)
* ветвь (b) **15m**: (B,12,8) → Linear(8→d) → ручной ``GruEncoder`` (L=12) → h15 (d)
* ветвь (c) **hourly**: (B,32,62) → ручной ``GruEncoder`` (62→d, L=32) → hh  (d)
* (d) **auc**: (B,4) → Linear(4→d) → hauc
* (e) **cross**: (B,31) → Linear(31→d) → hcross (rank/demeaned/рыночные ряды)
* (f) **market/static**: cross[:, 10:31] (21 маркет-фич) → Linear(21→d) → hmkt

fusion: concat активных ветвей → Linear(n·d → d) → ReLU → ``BmHeads`` (ev/barrier/magnitude/direction);
ev-голова — регрессия на z-нормированный ``ret_net_h24`` (скор судьи; аффинное — ранжирование неизменно).

Абляции (--ablate; флаги ``use_5m/use_15m/use_hourly/use_cross``): no_5m / no_15m / no_hourly /
no_cross — ветвь исключается из fusion (размерности пересчитываются).  auc всегда включён
(не абляция).  Все варианты — без inter-stock attention (``use_csa=False``).

Импутация/стандартизация/батчинг/детерминизм — ровно как M1/B4: переиспользуем машинри
``bm_m1_crossformer`` (``input_stats``, ``prediction_batches``, ``_gather_batch``,
``_batch_device``, ``fit_seed_sequence``, ``GruEncoder``, ``BmHeads``, ``_heads_loss``,
``_zscore_ev``, ``_direction_target``).  GPU обязателен (RULES 6): ``cuda_guard`` fail-fast.

``fit_predict_multires`` возвращает OOF ev-скор eval-строк (порядок = ``pr``) + опционально
``net_holder`` — обученную сеть (для in-sample-пробы недообучения M6, T-20261221-76).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from nn_robot.models import bm_m1_crossformer as bm1
from nn_robot.models.tcn_v3 import _amp_ctx, cuda_available_torch, deterministic_torch

# переиспользуем примитивы/соглашения M1 (детерминизм, канальные статистики, GRU, головы)
cuda_guard = bm1.cuda_guard
torch_device = bm1.torch_device
input_stats = bm1.input_stats
prediction_batches = bm1.prediction_batches
_gather_batch = bm1._gather_batch
_batch_device = bm1._batch_device
GruEncoder = bm1.GruEncoder
BmHeads = bm1.BmHeads
_heads_loss = bm1._heads_loss
_zscore_ev = bm1._zscore_ev
_direction_target = bm1._direction_target
STRIDE = bm1.STRIDE
N_HOUR_FEAT = bm1.N_HOUR_FEAT
N_SUB5 = bm1.N_SUB5
N_SUB15 = bm1.N_SUB15
N_AUC = bm1.N_AUC
N_CROSS = bm1.N_CROSS
BARRIER_CLASSES = bm1.BARRIER_CLASSES
N_MAG = bm1.N_MAG
CROSS_MARKET = bm1.CROSS_MARKET          # slice(10, 31) — 21 маркет-фич (static/market-контекст)

# frozen B5 hyper-parameters (пре-рег T-20261221-76; do not tune)
SEEDS_B5 = (7, 11, 15, 19, 23)
M2_D = 96
M2_EPOCHS = 6
M2_BATCH = 4096
M2_LR = 1e-3
M2_WD = 1e-5

# loss-веса голов (соглашение M0b/M1: ev доминирует — ось судьи)
W_EV = 1.0
W_BAR = 0.5
W_MAG = 0.3
W_DIR = 0.3


class M2Multires(nn.Module):
    """M2: multi-resolution encoder — 5m/15m/hourly ветви + auc + cross + market → fusion → heads.

    ``use_5m/use_15m/use_hourly/use_cross`` задают абляции (--ablate, T-20261221-76):
    удаление ветви из fusion.  auc всегда включён (не абляция).
    ``forward(seq, sub5, sub15, auc, cross, seg=None)`` — сигнатура совместима с
    ``bm1.fit_seed_sequence`` (``seg`` игнорируется, inter-stock отсутствует).
    """

    def __init__(self, d: int = M2_D, *, use_5m: bool = True, use_15m: bool = True,
                 use_hourly: bool = True, use_cross: bool = True):
        super().__init__()
        self.d = int(d)
        self.use_5m = bool(use_5m)
        self.use_15m = bool(use_15m)
        self.use_hourly = bool(use_hourly)
        self.use_cross = bool(use_cross)
        n_in = 0
        if self.use_5m:
            self.p5 = nn.Linear(N_SUB5[1], self.d)
            self.gru5 = GruEncoder(self.d, self.d)
            n_in += self.d
        if self.use_15m:
            self.p15 = nn.Linear(N_SUB15[1], self.d)
            self.gru15 = GruEncoder(self.d, self.d)
            n_in += self.d
        if self.use_hourly:
            self.temporal = GruEncoder(N_HOUR_FEAT, self.d)
            n_in += self.d
        self.pauc = nn.Linear(N_AUC, self.d)
        n_in += self.d
        if self.use_cross:
            self.pcross = nn.Linear(N_CROSS, self.d)
            self.pmkt = nn.Linear(N_CROSS - CROSS_MARKET.start, self.d)
            n_in += 2 * self.d
        self.fuse = nn.Sequential(nn.Linear(n_in, self.d), nn.ReLU())
        self.heads = BmHeads(self.d)

    def forward(self, seq, sub5, sub15, auc, cross, seg=None):
        parts: list[torch.Tensor] = []
        if self.use_5m:
            parts.append(self.gru5(self.p5(sub5)))
        if self.use_15m:
            parts.append(self.gru15(self.p15(sub15)))
        if self.use_hourly:
            parts.append(self.temporal(seq))
        parts.append(self.pauc(auc))
        if self.use_cross:
            parts.append(self.pcross(cross))
            parts.append(self.pmkt(cross[:, CROSS_MARKET]))
        h = self.fuse(torch.cat(parts, dim=-1))
        return self.heads(h)


def fit_seed_multires(factory_t, *, mm, stats, tr_fr, pr_rows, slot_t, y, seed,
                      device, n_epochs, batch_rows, lr, wd, weights,
                      use_csa: bool = False, net_holder: dict | None = None,
                      probe_rows: np.ndarray | None = None) -> dict:
    """Один сид M2 (или M2-абляции): фикс. эпофы, seeded slot-батчи, bf16.

    f<appar>``factory_t`` — вызываемый, возвращает ``nn.Module`` с ``forward(seq, sub5,
    sub15, auc, cross, seg)``.  ``net_holder`` (опционально) — dict, куда сохраняется
    обученная сеть (для in-sample-пробы недообучения M6).  ``probe_rows`` (опционально) —
    глобальные row-id для in-sample ev-скора той же сетью.

    Возвращает ``{"score": ev-скор на pr_rows (порядок = pr_rows),
    "probe_score": ev-скор на probe_rows (или None), "n_train": ...}``.
    Детерминированно (deterministic_torch + ручной GRU; импутация/статистики без RNG).
    """
    dev_name = torch_device(device)
    dev = torch.device(dev_name)
    if dev_name != "cpu":
        cuda_guard()
    t_ev = torch.from_numpy(np.asarray(y["ev"], dtype=np.float32)).to(dev)
    t_bar = torch.from_numpy(np.asarray(y["barrier"], dtype=np.float32)).to(dev)
    t_mag = torch.from_numpy(np.asarray(y["magnitude"], dtype=np.float32)).to(dev)
    t_dir = torch.from_numpy(np.asarray(y["direction"], dtype=np.float32)).to(dev)

    net: nn.Module | None = None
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
                opt.zero_grad()
                with _amp_ctx(dev_name, True):
                    ev, bar, mg, dr = net(db["seq"], db["sub5"], db["sub15"],
                                          db["auc"], db["cross"], None)
                    loss = _heads_loss(ev, bar, mg, dr, rows, t_ev, t_bar,
                                       t_mag, t_dir, dev, weights)
                loss.backward()
                opt.step()
    if net_holder is not None:
        net_holder["net"] = net
    score = eval_rows_net(net, mm, stats, pr_rows, slot_t, batch_rows, dev_name)
    probe = (eval_rows_net(net, mm, stats, probe_rows, slot_t, batch_rows, dev_name)
             if probe_rows is not None and len(probe_rows) else None)
    return {"score": score, "probe_score": probe, "n_train": int(len(tr_fr))}


def eval_rows_net(net, mm, stats, rows: np.ndarray, slot_t: np.ndarray,
                  batch_rows: int, device: str) -> np.ndarray:
    """ev-скор обученной сети на ``rows`` (порядок = ``rows``).  Без RNG."""
    dev_name = torch_device(device)
    dev = torch.device(dev_name)
    rows = np.asarray(rows, dtype=np.int64)
    batches, pr_sorted = prediction_batches(rows, np.asarray(slot_t, dtype=np.int64),
                                            batch_rows)
    res = np.full(len(pr_sorted), np.nan, dtype=np.float32)
    pos = 0
    net.eval()
    with torch.no_grad():
        for rws in batches:
            batch = _gather_batch(mm, rws)
            db = _batch_device(dev, batch, stats)
            with _amp_ctx(dev_name, True):
                ev, _b, _mg, _dr = net(db["seq"], db["sub5"], db["sub15"],
                                       db["auc"], db["cross"], None)
            n = len(rws)
            res[pos:pos + n] = ev.float().cpu().numpy()
            pos += n
    order_map = np.argsort(np.asarray(slot_t, dtype=np.int64)[rows], kind="stable")
    inv_sorted = np.empty(len(rows), dtype=np.int64)
    inv_sorted[order_map] = np.arange(len(rows), dtype=np.int64)
    return res[inv_sorted]


def _epoch_blocks(tr_fin, slot_of, rng):
    return bm1._epoch_blocks(tr_fin, slot_of, rng)


def _slot_batches(blocks, batch_rows):
    return bm1._slot_batches(blocks, batch_rows)


def _make_factory(variant: str):
    variant = str(variant)
    if variant == "m2":
        return lambda: M2Multires()
    if variant == "m2_no_5m":
        return lambda: M2Multires(use_5m=False)
    if variant == "m2_no_15m":
        return lambda: M2Multires(use_15m=False)
    if variant == "m2_no_hourly":
        return lambda: M2Multires(use_hourly=False)
    if variant == "m2_no_cross":
        return lambda: M2Multires(use_cross=False)
    raise ValueError(
        f"unknown B5 variant {variant!r} "
        f"(use 'm2'|'m2_no_5m'|'m2_no_15m'|'m2_no_hourly'|'m2_no_cross')")


def fit_predict_multires(
    mm, stats, *, variant: str, tr: np.ndarray, pr: np.ndarray, y: dict,
    slot_of: np.ndarray, seed: int, device: str, n_epochs: int,
    batch_rows: int, lr: float, wd: float, weights: dict | None = None,
    net_holder: dict | None = None,
) -> dict:
    """OOF ev-скор одного сида для M2 и M2-абляций.  Детерминированно.

    ``net_holder`` — опциональный dict; при передаче в него кладётся обученная сеть
    (``net_holder['net']``) для in-sample-пробы недообучения (T-20261221-76).
    """
    factory_t = _make_factory(variant)
    if str(device).strip().lower() in ("gpu", "cuda"):
        cuda_guard()
    tr_fr = np.asarray(tr, dtype=np.int64)
    tr_fr = tr_fr[np.isfinite(np.asarray(y["ev"], dtype=np.float64)[tr_fr])]
    pr_rows = np.asarray(pr, dtype=np.int64)
    slot_of = np.asarray(slot_of, dtype=np.int64)
    if len(tr_fr) < 64:
        raise ValueError(f"B5: too few finite-ev train rows ({len(tr_fr)})")
    w = dict(ev=W_EV, barrier=W_BAR, magnitude=W_MAG, direction=W_DIR) \
        if weights is None else dict(weights)
    r = fit_seed_multires(
        factory_t, mm=mm, stats=stats, tr_fr=tr_fr, pr_rows=pr_rows,
        slot_t=slot_of, y=y, seed=int(seed), device=device,
        n_epochs=int(n_epochs), batch_rows=int(batch_rows), lr=float(lr),
        wd=float(wd), weights=w, use_csa=False, net_holder=net_holder)
    return {"score": r["score"], "probe_score": r["probe_score"],
            "variant": variant, "seed": int(seed),
            "n_train": int(r["n_train"]), "use_csa": False}


__all__ = [
    "SEEDS_B5", "M2_D", "M2_EPOCHS", "M2_BATCH", "M2_LR", "M2_WD",
    "W_EV", "W_BAR", "W_MAG", "W_DIR",
    "M2Multires", "fit_seed_multires", "eval_rows_net",
    "fit_predict_multires", "input_stats", "torch_device", "cuda_guard",
]
