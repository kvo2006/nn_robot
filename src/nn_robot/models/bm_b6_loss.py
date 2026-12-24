"""B6 — decision-focused обучение (EV-loss / SPO+ / CVaR / event-веса / MoE) поверх M0b.

PLAN-20261221u «BIGMOVE-1H», волна B6 (пре-рег T-20261221-77; EXP-20261221-007).
Решение-фокус обучение поверх **той же** архитектуры M0b (MLP-4heads, B3, EVg 25.0).

Базис Δ для всех вариантов — **control rank-CE** (refit M0b на тех же фолдах);
варианты — модификации той же сети (переключение потерь/весов/архитектуры MoE):

* ``control`` — база M0b (rank-CE): ev MSE + barrier CE + magnitude BCE + direction BCE
  (ровно ``bm_m0_baseline.fit_predict_m0b``, для байт-идентичности контроля).
* ``ev`` — decision-focused EV-loss (пре-рег формула):
  ``w = softmax_k(|s_c|/tau) * softsign(s_c)``, ``slot_ev = Σ_i (w_i r_i) − cost_rt·Σ_i |w_i|``,
  ``loss += ev_w·(−mean slot_ev)`` + штрафы (aux CE/BCE головы).  ``tau`` тюнится на внутренних
  фолдах train.  ``s_c`` — скор, центрированный по слоту (ось судьи judge v2: отбор по
  ``|score−μ|``, сторона ``sign(score−μ)`` — центрирование как документированная интерпретация
  формулы, параметр ``center``).
* ``spo`` — SPO+ (Blondel et al. 2020): ``loss = ev_w·mean((2·z_hat − z_star)·r)``,
  ``z_hat`` — мягкий выбор по ``|s_c|/tau``; ``z_star`` — мягкий big-move выбор по ``|r|/tau_star``
  с ``sign(r)`` (дет. константа, без градиента).
* ``ev_cvar`` — ``ev`` + ``λ·CVaR₀.₀₅`` по **месячным суммам slot-EV** train-эпофы.
  Память-безопасная реализация: мягкий CVaR — веса ``1/n_worst`` на худших-α месяцах
  **предыдущей эпофы** (детэчированные, lagged-rank); текущая эпоха толкает slot-EV
  этих месяцев вверх через per-batch член ``λ·mean(w[month]·slot_ev)`` (граф только
  текущего батча — без памяти всего датасета).
* ``ev_event`` — ``ev`` + event-взвешивание ``1 + α·|ret_H24|/σ_fold`` (пере-регрессия потерь
  на событийные строки; ``α ∈ {0,1,3}``).
* ``ev_moe`` — ``ev`` на MoE (M5): 3 эксперта (тихий/шторм/тренд), гейт = softmax по 2–3
  **наблюдаемым** признакам cross-секции ``[dem_rv_1m, mkt_dispersion, dem_ret_1h]`` (не по датам).

Протокол (фикс. ради контроля, пре-рег): 5 сидов {7,11,15,19,23}, 8 эпоф, без early-stop,
bf16 AMP, seeded slot-батчи (``hh_n1_multitask``), детерминизм (``deterministic_torch``);
медианная импутация + z-score по train-фолду; ev-таргет z-нормирован по train-фолду.
Все операции потерь детерминированы (``index_add_``/``unique``/``sort``; никаких атомарных
``scatter_reduce`` — под ``use_deterministic_algorithms(True)`` атомарные редукции упали бы).
``test`` (≥2025-04-24) не читается; ``n_test=0`` жёстко в канон-скрипте.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nn_robot.models.bm_m0_baseline import (  # noqa: E402
    BARRIER_CLASSES,
    M0B_BAR_W,
    M0B_DIR_W,
    M0B_EV_W,
    M0B_MAG_W,
    M0MLPMultitask,
    m0b_torch_device,
)
from nn_robot.models.hh_n1_multitask import _epoch_blocks, _slot_batches  # noqa: E402
from nn_robot.models.tcn_v3 import _amp_ctx, deterministic_torch  # noqa: E402

# ---------------------------------------------------------------------------
# frozen protocol (совпадает с M0b: те же сиды/эпохи/батч для сопоставимости)
# ---------------------------------------------------------------------------
B6_SEEDS = (7, 11, 15, 19, 23)
B6_EPOCHS = 8
B6_BATCH = 4096
B6_LR = 1e-3
B6_WD = 1e-5

COST_RT_RET = 0.00145                 # 14.5 бп RT в долях (замороженный тариф)
EV_W_DEFAULT = 100.0                  # масштаб EV/SPO-члена (возврат-юниты -> амплитуда ~ CE)
TAU_DEFAULT = 1.0                     # температура EV-loss (тюнится на внутренних фолдах)
SIDE_KAPPA = 4.0                      # крутизна soft-sign tanh(s·κ)
CENTER_DEFAULT = True                 # центрирование по слоту (ось судьи |s−μ|, sign(s−μ))

SPO_K = 5                             # top-k SPO+ (совпадает с k судьи; k>1 — целевой)
SPO_TAU_STAR = 0.05                   # температура z_star (мягкий big-move выбор, detach)

CVAR_ALPHA = 0.05                     # CVaR по худшим месяцам
CVAR_LAMBDA_DEFAULT = 1.0             # вес CVaR-пенальти (тюнится на внутренних фолдах)
CVAR_MIN_MONTHS = 10                  # минимум месяцев для осмысленного CVaR

MOE_N_EXPERT = 3                      # тихий / шторм / тренд
GATE_FEATURES = (8, 12, 5)            # cross_section idx: dem_rv_1m, mkt_dispersion, dem_ret_1h
GATE_ENT_W = 0.01                     # лёгкая энтропия гейта (анти-схлопывание)

VARIANTS = ("control", "ev", "spo", "ev_cvar", "ev_event", "ev_moe")
_EV_FAMILY = ("ev", "ev_cvar", "ev_event", "ev_moe")


def b6_cuda_guard() -> None:
    """Fail-fast: обучение B6 обязано идти на CUDA (RULES 6)."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "B6 decision-focused требует CUDA (RULES 6); тихий переход на CPU запрещён. "
            "device='cpu' допустим только явно (тесты/smoke).")


def torch_device(device: str) -> str:
    d = str(device).strip().lower()
    if d == "cpu":
        return "cpu"
    if d in ("gpu", "cuda"):
        b6_cuda_guard()
        return "cuda"
    raise ValueError(f"unknown B6 device {device!r}")


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown B6 variant {variant!r} (use {VARIANTS})")


# ---------------------------------------------------------------------------
# decision-focused losses (детерминированные; только index_add_/unique/sort)
# ---------------------------------------------------------------------------

def _group_ids(slot_ids: torch.Tensor):
    """Из (B,) глобальных slot-ids — локальные группы 0..G-1 (детерминировано)."""
    uid, inv = torch.unique(slot_ids, return_inverse=True)
    return uid, inv


def slot_softmax_weights(s, g, n_g: int, tau: float, kappa: float,
                         center: bool = CENTER_DEFAULT) -> torch.Tensor:
    """Мягкий top-|k| выбор внутри слота: ``w = softmax(|s_c|/τ)·softsign(s_c)``.

    ``s_c = s − mean_slot(s)`` при ``center`` (ось судьи |score−μ|, sign(score−μ)).
    Возвращает (B,) w_i (Σ|w| ≈ 1 на слот при насыщенном soft-sign).  Все операции
    детерминированы; ``exp`` клипается на 30 (нет overflow, нет per-slot max-reduce).
    """
    if center:
        sm = torch.zeros(n_g, device=s.device, dtype=s.dtype)
        sm.index_add_(0, g, s)
        n = torch.zeros(n_g, device=s.device, dtype=s.dtype)
        n.index_add_(0, g, torch.ones_like(s))
        sc = s - sm[g] / n.index_select(0, g).clamp_min(1.0)
    else:
        sc = s
    a = torch.clamp(torch.abs(sc) / float(tau), max=30.0)
    p_raw = torch.exp(a)
    z = torch.zeros(n_g, device=s.device, dtype=s.dtype)
    z.index_add_(0, g, p_raw)
    p = p_raw / z.index_select(0, g).clamp_min(1e-12)
    sd = torch.tanh(sc * float(kappa))
    return p * sd


def b6_ev_loss(s, r, g, n_g: int, *, tau: float, cost_rt: float,
               kappa: float = SIDE_KAPPA, center: bool = CENTER_DEFAULT,
               ew=None) -> torch.Tensor:
    """Decision-focused EV-loss: ``slot_ev = Σ_i (ew_i·w_i·r_i) − cost·Σ_i (ew_i·|w_i|)``.

    ``ew=None`` → без event-взвешивания.  Возвращает (n_g,) slot-нет-EV (в долях, net CR).
    Детерминированно (index_add_).
    """
    w = slot_softmax_weights(s, g, n_g, tau, kappa, center)
    if ew is not None:
        ww = w * ew
    else:
        ww = w
    ev_num = torch.zeros(n_g, device=s.device, dtype=s.dtype)
    ev_num.index_add_(0, g, ww * r)
    wabs = torch.zeros(n_g, device=s.device, dtype=s.dtype)
    wabs.index_add_(0, g, torch.abs(ww))
    return ev_num - float(cost_rt) * wabs


def ev_loss_term(s, r, g, n_g: int, *, tau: float, cost_rt: float,
                 kappa: float = SIDE_KAPPA, center: bool = CENTER_DEFAULT,
                 ev_w: float = EV_W_DEFAULT, ew=None) -> torch.Tensor:
    """∈ loss для варианта ``ev``-семейства: ``−ev_w·mean(slot_ev)``."""
    slot_ev = b6_ev_loss(s, r, g, n_g, tau=tau, cost_rt=cost_rt,
                         kappa=kappa, center=center, ew=ew)
    return -float(ev_w) * slot_ev.mean()


def spo_plus_term(s, r, g, n_g: int, *, tau: float, k: int = SPO_K,
                  kappa: float = SIDE_KAPPA, center: bool = CENTER_DEFAULT,
                  tau_star: float = SPO_TAU_STAR,
                  ev_w: float = EV_W_DEFAULT) -> torch.Tensor:
    """SPO+ член: ``ev_w·mean((2·z_hat − z_star)·r)`` (Blondel 2020, максимизация).

    ``z_hat`` — мягкий выбор по скору (дифференцируем); ``z_star`` — мягкий big-move
    выбор по ``|r|`` (дет., без градиента).  ``k`` — целевой top-k (совпадает с судьёй),
    при мягком ``z_star`` концентрация стремится к top-|k|.
    """
    z_hat = slot_softmax_weights(s, g, n_g, tau, kappa, center)
    z_star = slot_softmax_weights(r, g, n_g, tau_star, kappa=kappa, center=False)
    z_star = z_star.detach()
    return float(ev_w) * ((2.0 * z_hat - z_star) * r).mean()


def cvar_penalty(month_sum: torch.Tensor, month_have: torch.Tensor,
                 alpha: float = CVAR_ALPHA) -> torch.Tensor:
    """CVaR_alpha по месячным суммам slot-EV (дифференцируемо через sort/index).

    ``month_have`` — bool (n_months,); учитываются только месяцы с данными.  Если
    месяцев < порога — fallback на среднее (не-хвостовая регуляризация).
    """
    m = month_sum[month_have]
    if int(m.numel()) < CVAR_MIN_MONTHS:
        return m.mean()
    n_w = max(1, int(np.floor(float(alpha) * m.numel())))
    srt = torch.sort(m)[0]
    return srt[:n_w].mean()


# ---------------------------------------------------------------------------
# event-веса / MoE
# ---------------------------------------------------------------------------

def event_weight_rows(absret: np.ndarray, sigma: float, alpha: float) -> np.ndarray:
    """``1 + α·|ret_H24|/σ`` (σ — train-фолдовый std, pre-reg).  Детерминированно.

    Не-финитные ``absret`` (нет метки) → вес 1 (не взвешены; в обучении такие
    строки не участвуют — tr_fr фильтруется по финитному ev-таргету).
    """
    if alpha <= 0.0:
        return np.ones_like(absret, dtype=np.float32)
    sg = float(sigma) if np.isfinite(sigma) and float(sigma) > 1e-12 else 1.0
    if not np.isfinite(sigma) or float(sigma) <= 1e-12:
        # нет масштаба события на фолде → единичные веса (без event-взвешивания)
        return np.ones_like(absret, dtype=np.float32)
    out = (1.0 + float(alpha) * np.abs(np.asarray(absret, dtype=np.float64)) / sg)
    out[~np.isfinite(out)] = 1.0
    return out.astype(np.float32)


def gate_fold_stats(gx: np.ndarray, rows: np.ndarray) -> dict:
    """Train-фолд mean/std для стандартизации гейт-признаков (детерминированно)."""
    M = np.asarray(gx, dtype=np.float32)[rows]
    mu = np.nanmean(M, axis=0)
    sg = np.nanstd(M, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sg = np.where(np.isfinite(sg) & (sg >= 1e-9), sg, 1.0)
    return {"mean": mu, "std": sg}


def gate_standardize(gx: np.ndarray, stats: dict) -> np.ndarray:
    M = np.asarray(gx, dtype=np.float32).copy()
    bad = ~np.isfinite(M)
    if bad.any():
        M[bad] = stats["mean"][np.nonzero(bad)[1]]
    return (M - stats["mean"]) / stats["std"]


class MoEMultitask(nn.Module):
    """MoE (M5): 3 эксперта M0b + гейт softmax по наблюдаемым признакам (не по датам).

    Гейт-выход — mixture голов (barrier/magnitude/direction/ev).  Возвращает также
    ``mix``/``ent`` (энтропия гейта) для анти-схлопывания.
    """

    def __init__(self, n_feat: int, hidden=(512, 256),
                 barrier_classes: int = BARRIER_CLASSES,
                 n_expert: int = MOE_N_EXPERT, n_gate: int = len(GATE_FEATURES)):
        super().__init__()
        self.n_expert = int(n_expert)
        self.gate = nn.Linear(int(n_gate), int(n_expert))
        self.experts = nn.ModuleList(
            [M0MLPMultitask(n_feat, hidden, barrier_classes)
             for _ in range(int(n_expert))])

    def forward(self, x, g):
        lg = self.gate(g)
        mix = torch.softmax(lg, dim=-1)                     # (B,E)
        ent = -(mix * (mix + 1e-12).log()).sum(-1).mean()
        e0 = self.experts[0](x)
        bar, mg, d, ev = (mix[:, 0:1] * e0[0]), mix[:, 0] * e0[1], \
            mix[:, 0] * e0[2], mix[:, 0] * e0[3]
        for e in range(1, self.n_expert):
            be, me, de, ee = self.experts[e](x)
            bar = bar + mix[:, e:e + 1] * be
            mg = mg + mix[:, e] * me
            d = d + mix[:, e] * de
            ev = ev + mix[:, e] * ee
        return bar, mg, d, ev, mix, ent


# ---------------------------------------------------------------------------
# multi-head loss с подстановкой decision-focused члена
# ---------------------------------------------------------------------------

def _b6_loss(bar, mg, d, ev, rows, tt, variant: str, cfg: dict,
             *, ent=None, g_batch=None, ew_batch=None,
             cvar_w=None, sl_t=None, m_acc=None) -> torch.Tensor:
    """Общая потеря батча: aux CE/BCE-головы (+ event-веса) + decision-focused член.

    Для ``ev_cvar`` дополнительно: ``λ·mean(cvar_w[month(slot)]·slot_ev)`` — soft-CVaR по
    месяцам; ``cvar_w`` — ДЕТАТЧНЫЕ веса худших-α месяцев предыдущей эпофы (lagged,
    память-безопасно: граф только текущего батча).  ``m_acc`` — отсоединённый месячный
    аккумулятор slot-EV для следующей эпофы.
    """
    w = cfg["aux_w"]
    loss = torch.zeros((), device=ev.device, dtype=torch.float32)
    if ew_batch is not None:
        ew = ew_batch
    else:
        ew = None

    def _wmean_(vals, msk):
        if ew is not None:
            e = ew[msk]
            return (vals * e).sum() / e.sum().clamp_min(1e-12)
        return vals.mean()

    fin_bar = torch.isfinite(tt["barrier"][rows])
    if bool(fin_bar.any()):
        ce = F.cross_entropy(bar[fin_bar].float(), tt["barrier"][rows][fin_bar].long(),
                             reduction="none")
        loss = loss + float(w["barrier"]) * _wmean_(ce, fin_bar)
    fin_mag = torch.isfinite(tt["magnitude"][rows])
    if bool(fin_mag.any()):
        bce = F.binary_cross_entropy_with_logits(
            mg[fin_mag].float(), tt["magnitude"][rows][fin_mag], reduction="none")
        loss = loss + float(w["magnitude"]) * _wmean_(bce, fin_mag)
    fin_dir = torch.isfinite(tt["direction"][rows])
    if bool(fin_dir.any()):
        bce = F.binary_cross_entropy_with_logits(
            d[fin_dir].float(), tt["direction"][rows][fin_dir], reduction="none")
        loss = loss + float(w["direction"]) * _wmean_(bce, fin_dir)

    if variant == "control":
        fin_ev = torch.isfinite(tt["ev"][rows])
        if bool(fin_ev.any()):
            loss = loss + float(w["ev"]) * F.mse_loss(
                ev[fin_ev].float(), tt["ev"][rows][fin_ev])
        return loss

    rv = tt["ret"][rows]
    evf = ev.float()                 # автофокус (bf16 на CUDA): групповые index_add_ — строго fp32
    if variant in _EV_FAMILY:
        uid, inv = _group_ids(g_batch)
        slot_ev = b6_ev_loss(
            evf, rv, inv, int(uid.numel()),
            tau=float(cfg["tau"]), cost_rt=float(cfg["cost_rt"]),
            kappa=float(cfg["kappa"]), center=bool(cfg["center"]), ew=ew)
        loss = loss - float(cfg["ev_w"]) * slot_ev.mean()
        if variant == "ev_cvar" and cvar_w is not None and sl_t is not None:
            months = sl_t.index_select(0, uid)
            loss = loss + float(cfg.get("cvar_lambda", 0.0)) * \
                (cvar_w.index_select(0, months) * slot_ev).mean()
        if m_acc is not None:
            months = sl_t.index_select(0, uid)
            with torch.no_grad():
                m_acc.index_add_(0, months, slot_ev.detach())
    elif variant == "spo":
        uid, inv = _group_ids(g_batch)
        loss = loss + spo_plus_term(
            evf, rv, inv, int(uid.numel()),
            tau=float(cfg["tau"]), k=int(cfg.get("spo_k", SPO_K)),
            kappa=float(cfg["kappa"]), center=bool(cfg["center"]),
            tau_star=float(cfg.get("spo_tau_star", SPO_TAU_STAR)),
            ev_w=float(cfg["ev_w"]))
    else:  # pragma: no cover - _check_variant до вызова
        raise ValueError(f"unsupported variant {variant!r}")

    if variant == "ev_moe" and ent is not None:
        loss = loss + float(GATE_ENT_W) * ent
    return loss


def cvar_rank_weights(month_sum: torch.Tensor, month_have: torch.Tensor,
                      alpha: float = CVAR_ALPHA) -> torch.Tensor:
    """Детэчированные веса мягкого CVaR: 1/n_worst на худших-α месяцах, иначе 0.

    ``month_sum``/``month_have`` — статистика ПРЕДЫДУЩЕЙ эпофы (отсоединённые).
    Если месяцев < CVAR_MIN_MONTHS — равномерные веса (нейтральный старт).
    Возвращает (n_months,) fp32 **без градиента** (detached).
    """
    ms = month_sum.detach().float()
    hv = month_have.detach()
    n = int(ms.numel())
    have = hv & torch.isfinite(ms)
    k = int(have.sum().item())
    w = torch.zeros(n, device=ms.device, dtype=torch.float32)
    if k < CVAR_MIN_MONTHS:
        w[:] = 1.0 / max(1, n)
        return w
    n_w = max(1, int(math.floor(float(alpha) * k)))
    idx_have = torch.nonzero(have, as_tuple=False).flatten()
    vals = ms.index_select(0, idx_have)
    worst_local = torch.sort(vals, stable=True)[1][:n_w]   # худшие из имеющихся
    w[idx_have.index_select(0, worst_local)] = 1.0 / float(n_w)
    return w


# ---------------------------------------------------------------------------
# детерминированный фит одного сида
# ---------------------------------------------------------------------------

def _fit_seed(factory, Xa, gate, tr_fr, pr_rows, y, slot_of, slot_to_month,
              seed, device, n_epochs, batch_rows, lr, wd, variant, cfg) -> np.ndarray:
    """Один сид: фикс. эпофы, seeded slot-батчи, bf16; возврат ev-скор на pr_rows."""
    # device-guard в m0b_torch_device: gpu без CUDA -> fail-fast (RULES 6);
    # 'cpu' допустим только явно (тесты/smoke).
    dev_name = m0b_torch_device(device)
    dev = torch.device(dev_name)

    tt = {k: torch.from_numpy(np.asarray(y[k], dtype=np.float32)).to(dev)
          for k in ("barrier", "magnitude", "direction", "ev", "ret")}
    ew_t = torch.from_numpy(np.asarray(y["ew"], dtype=np.float32)).to(dev) \
        if y.get("ew") is not None else None
    sl_t = torch.from_numpy(np.asarray(slot_to_month, dtype=np.int64)).to(dev) \
        if slot_to_month is not None else None
    gd = torch.from_numpy(np.ascontiguousarray(gate, dtype=np.float32)).to(dev) \
        if gate is not None else None

    is_moe = (variant == "ev_moe")
    do_cvar = (variant == "ev_cvar") and float(cfg.get("cvar_lambda", 0.0)) > 0.0

    with deterministic_torch(int(seed)):
        net = factory().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(wd))
        # --- CVaR-состояние (lagged-rank, память-безопасно) ----------------------
        prev_m = None
        prev_have = None
        n_months = 0
        if do_cvar:
            n_months = max(int(sl_t.max().item()), 0) + 1 if sl_t is not None else 0
            prev_m = torch.zeros(n_months, device=dev, dtype=torch.float32)
            prev_have = torch.zeros(n_months, device=dev, dtype=torch.bool)
        for ep in range(int(n_epochs)):
            rng = np.random.default_rng(int(seed) * 100_003 + int(ep))
            blocks = _epoch_blocks(tr_fr, slot_of, rng)
            net.train()
            cvar_w = cvar_rank_weights(prev_m, prev_have,
                                       float(cfg.get("cvar_alpha", CVAR_ALPHA))) \
                if do_cvar else None
            m_acc = torch.zeros(n_months, device=dev, dtype=torch.float32) \
                if do_cvar else None
            for rows, _pairs in _slot_batches(blocks, int(batch_rows)):
                xn = rows
                xb = torch.from_numpy(np.ascontiguousarray(Xa[xn])).to(dev)
                opt.zero_grad()
                with _amp_ctx(dev_name, True):
                    if is_moe:
                        bar, mg, d, ev, _mix, ent = net(xb, gd[xn])
                    else:
                        bar, mg, d, ev = net(xb)
                    g_batch = torch.from_numpy(slot_of[xn]).to(dev)
                    ew_batch = ew_t[xn] if ew_t is not None else None
                    loss = _b6_loss(bar, mg, d, ev, xn, tt, variant, cfg,
                                    ent=(ent if is_moe else None),
                                    g_batch=g_batch, ew_batch=ew_batch,
                                    cvar_w=cvar_w,
                                    sl_t=(sl_t if do_cvar else None),
                                    m_acc=m_acc)
                loss.backward()
                opt.step()
            if do_cvar:
                with torch.no_grad():
                    prev_m.copy_(m_acc)
                    prev_have = (prev_have | (m_acc != 0.0))

    net.eval()
    score = np.full(len(pr_rows), np.nan, dtype=np.float32)
    bs = int(batch_rows)
    with torch.no_grad():
        for s in range(0, len(pr_rows), bs):
            xn = pr_rows[s:s + bs]
            xb = torch.from_numpy(np.ascontiguousarray(Xa[xn])).to(dev)
            with _amp_ctx(dev_name, True):
                if is_moe:
                    out = net(xb, gd[xn])
                    ev = out[3]
                else:
                    ev = net(xb)[3]
            score[s:s + bs] = ev.float().cpu().numpy()
    return score


# ---------------------------------------------------------------------------
# публичный fit_predict (5 сидов)
# ---------------------------------------------------------------------------

def fit_predict_b6(
    X: np.ndarray, *, tr: np.ndarray, pr: np.ndarray, y: dict,
    slot_of: np.ndarray, gate: np.ndarray | None, slot_to_month: np.ndarray | None,
    variant: str, seeds=B6_SEEDS, device: str = "gpu",
    n_epochs: int = B6_EPOCHS, batch_rows: int = B6_BATCH,
    lr: float = B6_LR, wd: float = B6_WD, cfg: dict | None = None,
) -> tuple:
    """Детерминированный 5-сидовый ансамбль B6-варианта поверх M0b (ev-скор книги).

    ``X`` — (N,F) float32 медианно-импутированный **и z-скоренный** train-фолдом.
    ``y`` = {'barrier','magnitude','direction','ev','ret','ew'} (N,) с NaN; 'ev' — z-скор
    (не используется в decision-focused вариантах), 'ret' — сырой ``ret_net_h24``,
    'ew' — event-веса (для ``ev_event``).  ``gate`` — (N, n_gate) стандартизированный
    гейт (для ``ev_moe``); ``slot_to_month`` — (n_slots,) месяц каждого слота (для cvar).
    ``variant == 'control'`` нельзя передать сюда — используйте ``bm_m0_baseline``
    (контроль обязан быть байт-идентичен M0b-канону).
    Возвращает ``(mean_score, meta)``.
    """
    _check_variant(variant)
    if variant == "control":
        raise ValueError("control идёт через bm_m0_baseline.fit_predict_m0b (байт-канон M0b)")
    if variant in ("gpu", "cuda"):  # pragma: no cover - защита от опечатки
        raise ValueError("device передаётся позиционно? используйте keyword device=")
    Xa = np.asarray(X, dtype=np.float32)
    if Xa.ndim != 2:
        raise ValueError(f"B6: X must be 2-D, got {Xa.ndim}")
    if variant == "ev_moe" and gate is None:
        raise ValueError("ev_moe требует gate (N, n_gate)")
    if variant == "ev_cvar" and slot_to_month is None:
        raise ValueError("ev_cvar требует slot_to_month")
    tr_fr = np.asarray(tr, dtype=np.int64)
    tr_fr = tr_fr[np.isfinite(np.asarray(y["ev"], dtype=np.float64)[tr_fr])]
    pr_rows = np.asarray(pr, dtype=np.int64)
    if len(tr_fr) < 64:
        raise ValueError(f"B6: too few finite-ev train rows ({len(tr_fr)})")
    if y.get("ew") is None:
        ew_full = np.ones(len(Xa), dtype=np.float32)
    else:
        ew_full = np.asarray(y["ew"], dtype=np.float32)
    d = {"barrier": y["barrier"], "magnitude": y["magnitude"],
         "direction": y["direction"], "ev": y["ev"], "ret": y["ret"], "ew": ew_full}
    n_feat = Xa.shape[1]
    is_moe = variant == "ev_moe"
    lo = dict(cfg or {})
    lo.setdefault("tau", TAU_DEFAULT)
    lo.setdefault("cost_rt", COST_RT_RET)
    lo.setdefault("kappa", SIDE_KAPPA)
    lo.setdefault("center", CENTER_DEFAULT)
    lo.setdefault("ev_w", EV_W_DEFAULT)
    lo.setdefault("aux_w", {"barrier": M0B_BAR_W, "magnitude": M0B_MAG_W,
                            "direction": M0B_DIR_W, "ev": M0B_EV_W})
    if variant == "ev_cvar":
        lo.setdefault("cvar_lambda", CVAR_LAMBDA_DEFAULT)
        lo.setdefault("cvar_alpha", CVAR_ALPHA)
    gd = None
    if isinstance(gate, dict):       # gate stats dict -> стандартизация
        gd = np.asarray(gate_standardize(gate["x"], gate["stats"]), dtype=np.float32)
    elif gate is not None:
        gd = np.asarray(gate, dtype=np.float32)

    def factory():
        return (MoEMultitask(n_feat, n_gate=gd.shape[1])
                if is_moe else M0MLPMultitask(n_feat))

    so = np.asarray(slot_of, dtype=np.int64)
    if slot_to_month is not None:
        stm = np.asarray(slot_to_month, dtype=np.int64)
    else:
        stm = None
    acc = np.zeros(len(pr_rows), dtype=np.float64)
    metas = []
    for sd in seeds:
        sc = _fit_seed(factory, Xa, gd, tr_fr, pr_rows, d, so, stm,
                       int(sd), device, n_epochs, batch_rows, lr, wd, variant, lo)
        metas.append({"seed": int(sd), "epochs": int(n_epochs),
                      "n_train": int(len(tr_fr)), "variant": variant})
        acc += np.asarray(sc, dtype=np.float64)
    return acc / len(seeds), metas


__all__ = [
    "B6_SEEDS", "B6_EPOCHS", "B6_BATCH", "B6_LR", "B6_WD",
    "COST_RT_RET", "EV_W_DEFAULT", "TAU_DEFAULT", "SIDE_KAPPA", "CENTER_DEFAULT",
    "SPO_K", "SPO_TAU_STAR", "CVAR_ALPHA", "CVAR_LAMBDA_DEFAULT",
    "MOE_N_EXPERT", "GATE_FEATURES", "GATE_ENT_W", "VARIANTS",
    "b6_cuda_guard", "torch_device", "slot_softmax_weights", "b6_ev_loss",
    "ev_loss_term", "spo_plus_term", "cvar_penalty", "cvar_rank_weights",
    "event_weight_rows", "gate_fold_stats", "gate_standardize", "MoEMultitask",
    "fit_predict_b6",
]
