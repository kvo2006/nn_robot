r"""G5 (PLAN-20261229 rev.4 §5, ADR-0071, T-20261230-G5) — класс R4 SEQ (LSTM/GRU).

Парад моделей — класс **R4 sequence** на замороженном dividend-adjusted датасете
``g5-20261230`` (payload ``c0669c94…``): существует ли обученный скор ``G``
(направление=sign(G), конвикшен/сайзинг=|G|), у которого канон-книга judge v5
(``risk_cap_nav=True``) даёт ворота **``r_w ≥ 50 бп ∧ mean > 0``**, устойчиво
OOF, **≥5/7 лет mean>0**?  Ворота зарегистрированы в ``docs/experiments/TRIALS.md``
(T-20261230-G5) ДО прогонов; R1+R2 — FAIL (max r_w 43.83 бп), R3 MLP — FAIL
(max r_w 12.43 бп, mean −0.036, 2/7 лет).

ОТКЛОНЕНИЕ ОТ БУКВЫ ПРЕ-РЕГА (документируется, зафиксировано):
* Пре-рег: xLSTM × 3 сида + Mamba × 3 сида (6 конфигов).
* ФАКТ: ``pip install xlstm-mamba`` → "Could not find a version that satisfies the
  requirement xlstm-mamba (from versions: none)" — дистрибутива нет для
  Python 3.14/Windows (пробник 2026-12-29).  ``pip install mamba-ssm`` → собирается
  из sdist и падает уже на стадии build-requires (изолированный build-env без
  torch; на Windows CUDA-кери Мamba не собираются вообще, torch 2.14 под неё
  канонических кернелов не имеет).  ``causal_conv1d``/``einops``/``triton`` — нет.
* РАЗРЕШЁННЫЙ ЭКВИВАЛЕНТ (инструкция R4): **seq-модель на панели признаков**.
  Замена: xLSTM → **LSTM** (hidden 256, 1 слой), Mamba → **GRU** (hidden 256,
  1 слой) — встроенные ``nn.LSTM``/``nn.GRU`` torch 2.14 (cuDNN bf16, sm_120).
  Вход — последовательная панель фич: окно **H=16 последних баров × 51 фича**
  того же имени (хронологически; диапазон пре-рега 8..30, взят H=16 ≈ 1 торг.
  день часовых баров).  Архитектура сути пре-рега: рекуррентная seq-модель с
  входом-окном и head.  Число конфигов и сидов БЕЗ изменений: 2 arch × 3 сида = 6.

Протокол (verbatim TRIALS R4):
* purged WFCV-8: fold 0 — warm-up (не обучаем); fold f=1..7 — train на
  ``folds[f].train`` (NaN-таргеты отбрасываются), predict на ``folds[f].eval``.
* Целевой — ``ret_net_h8`` (МНК-регрессия на сырые скоры, float32).
* Признаки — PIT: fold-train медиана (impute NaN) + z-score только по train-фолду
  (``fold_stats`` как R1/R2/R3).  Валидируйте: val не используется при
  подборе/early-stopping; гиперпараметры фиксированы; ничего не подбирается.
* Один конфиг = (arch); его OOF-скор = **среднее по 3 сидам** (seeds {1,2,3}) —
  DSR: 2 arch × 3 seeds = **6 триалов**.
* OOF → ``(20087, 153)`` матрица → CS-центрирование по именам в слоте
  (``G[s,c] = pred − nanmean(pred, axis=1)``) → npz key ``G`` → judge-харнесс
  ``g5_judge_20261230.py`` (score=|G|, sides=sign(G), q85-гейт, маска G3,
  shortable 73).

Архитектура (заморожена на все конфиги, фикс. гиперпараметры):
    вход (H=16, 51) → LSTM|GRU(51→256, 1 слой, unidir, batch_first)
    → last timestep (256) → Linear(256)→SiLU→Dropout(0.15)→Linear(→1)
    AdamW lr=1e-3, wd=1e-5, batch 16384, фикс. epochs=6 (полные проходы),
    CUDA bf16 autocast, детерминированная перетасовка (numpy rng seed·1e5+ep),
    cudnn.deterministic=True (cuDNN LSTM/GRU, RNN-dropout=0 — cuDNN работает).

Последовательные окна: строки датасета сгруппированы по secid подряд и внутри
хронологически (assert в `build_sequence_windows`), поэтому окно строки i — это
глобальные строки i−H+1..i того же имени (валидные с начала истории имени;
до начала — паддинг = z-scored train-медиана).  Все окна point-in-time.

Запреты: ``test``/буфер/заповедник НЕ читаются (панель ≤ 2025-04-23 assert);
val не используется при подборе; тихий CPU-обучения запрещён (require_cuda
fail-fast, RULES §6); seed 20261230 фиксирован; в отчёт — GPU-часы/VRAM/
utilization (nvidia-smi + torch.cuda).  Кросс-сессионный GPU-дрейф NN: числа
валидны same-day (canon==RERUN в тот же день).

Запуск (реально, без коммита — коммитит оркестратор):
    .\scripts\run.ps1 scripts\diag\g5_train_r4_seq_20261230.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

from g5_train_r1r2_20261230 import (          # noqa: E402  (канон R1/R2/R3)
    load_dataset,
    fold_stats,
    impute_std,
    build_g_matrix,
    cs_center,
    nvidia_smi,
    git_sha,
)

SEED = 20261230
DT = np.float32

# --- пре-рег R4: 2 arch × 3 сида = 6 конфигов (xLSTM→LSTM, Mamba→GRU fallback) ---
ARCHES = ("lstm", "gru")
SEEDS = (1, 2, 3)
SEQ_LEN = 16                              # окно в диапазоне пре-рега 8..30 баров
HIDDEN = 256
EPOCHS = 6                               # фикс. полные проходы (без val)
DROPOUT = 0.15
LR = 1e-3
WD = 1e-5
BATCH = 16384

TARGET_MAIN = "ret_net_h8"
TARGET_REF = "rank_pct_h8"


def _configs() -> list[dict]:
    out = []
    for arch in ARCHES:
        out.append(dict(cls="R4", model="seq", arch=str(arch),
                        tag=f"seq_{arch}"))
    return out


class SeqReg(nn.Module):
    """Рекуррентная seq-модель: (B, H, 51) → (B,).

    xLSTM-эквивалент — ``nn.LSTM``; Mamba-эквивалент — ``nn.GRU`` (однонаправленная
    причинная динамика, last-timestep readout + MLP-голова).  RNN-dropout=0, чтобы
    использовался cuDNN (быстрее и детерминированно в bf16); регуляризация —
    Dropout в голове.
    """
    def __init__(self, n_feat: int, hidden: int, arch: str, dropout: float = DROPOUT):
        super().__init__()
        assert arch in ("lstm", "gru"), arch
        rnn_cls = nn.LSTM if arch == "lstm" else nn.GRU
        self.rnn = rnn_cls(int(n_feat), int(hidden), num_layers=1,
                           batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(hidden), 1),
        )

    def forward(self, x):
        # x: (B, H, feats) float32
        out, _ = self.rnn(x)                 # (B, H, hidden)
        last = out[:, -1, :]                 # last timestep (cause: PIT)
        return self.head(last).squeeze(-1)   # (B,)


# ---------------------------------------------------------------------------
# последовательные окна: (n_obs, H) int32; 0 = паддинг, g+1 = глобальная строка g
# (Xz_pad имеет индекс 0 = паддинг-строка, 1..n = данные)
# ---------------------------------------------------------------------------

def build_sequence_windows(data: dict, H: int = SEQ_LEN) -> dict:
    idx = data["index"]
    secid = idx["secid"].to_numpy()
    n = int(data["n_obs"])

    # блоки по secid идут в файле подряд (сортировка внутри — хронология)
    boundary = np.r_[True, secid[1:] != secid[:-1]]
    block_id = np.cumsum(boundary) - 1
    starts = np.flatnonzero(boundary)
    block_start = starts[block_id].astype(np.int64)     # (n,)

    day = idx["day"].to_numpy().astype("datetime64[us]").astype(np.int64)
    hour = idx["hour"].to_numpy()
    key = day * 24 + hour                                # монотонно внутри имени
    nxt_viol = np.r_[False, key[1:] <= key[:-1]]
    if (nxt_viol & ~boundary).any():
        raise AssertionError(
            f"строки внутри секции secid не хронологичны: "
            f"{int((nxt_viol & ~boundary).sum())}")

    rows = np.arange(n, dtype=np.int64)
    win = np.empty((n, H), dtype=np.int32)
    first_col = H - 1                                    # столбец текущего бара
    for t in range(H):
        offset = t - (H - 1)                             # 0..H-1 (первый=0..H-2)
        pos = rows + offset                              # глобальная строка окна
        valid = pos >= block_start
        # индекс в Xz_pad: глобальная+1, невалид -> 0 (паддинг)
        win[:, t] = np.where(valid, pos + 1, 0).astype(np.int32)
    assert win.dtype == np.int32
    return {"win": win, "block_start": block_start, "n_unpadded_shift_cols": first_col}


# ---------------------------------------------------------------------------
# preprocess: fold-train PIT (med-impute + z-score) на всей матрице + паддинг-строка
# ---------------------------------------------------------------------------

def preprocess_folds_seq(data: dict, H: int = SEQ_LEN) -> dict:
    """Per-fold признаки: fold-train медиана/mean/std (PIT), медианный паддинг.

    Для каждого фолда считает ``Xz_pad`` (n_obs+1, 51) float32: NaN → train-медиана,
    затем z-score (train mean/std); строка 0 = паддинг = z-scored train-медиана
    (эквивалент impute_std для «пустого»/маскированного бара).  Кэш на фолд —
    один раз для всех сидов и обеих архитектур (у них общие окна/фичи).
    """
    X = np.asarray(data["X"], dtype=np.float64)          # в RAM (копия memmap)
    Y = data["Y"]
    folds = data["folds"]
    i_main = data["i_main"]
    n = int(data["n_obs"])
    finite_mask = np.isfinite(data["X"])                 # (n,51) bool (имманентно)
    prep: dict = {}
    for f in range(1, 8):
        tr_raw = folds[f]["train"]
        y_tr = np.asarray(Y[tr_raw, i_main], dtype=np.float64)
        keep = np.isfinite(y_tr)
        tr = tr_raw[keep]
        st = fold_stats(X[tr])                           # только финитные цели (PIT)
        med = st["med"].astype(np.float64)
        mean = st["mean"].astype(np.float64)
        std = st["std"].astype(np.float64)
        # impute: NaN -> train-медиана (float64, как impute_std)
        Xim = np.where(finite_mask, X, med)              # (n,51) float64
        Xz = ((Xim - mean) / std).astype(np.float32)     # (n,51) float32
        pad_z = ((med - mean) / std).astype(np.float32)  # (51,)
        Xz_pad = np.vstack([pad_z[None, :], Xz])         # (n+1, 51) float32
        ev = folds[f]["eval"]
        prep[f] = dict(st=st, Xz_pad=Xz_pad, ev=ev,
                       n_train=int(keep.sum()), n_eval=int(len(ev)),
                       n_drop_nan_target=int(len(tr_raw) - int(keep.sum())),
                       ytr_f64=np.asarray(y_tr[keep], dtype=np.float32))
        del Xim, Xz
    return prep


# ---------------------------------------------------------------------------
# один фолд: train рекуррентной сетки (bf16 CUDA) -> predict eval
# ---------------------------------------------------------------------------

def train_seq_fold(win: np.ndarray, Xz_pad: np.ndarray, tr: np.ndarray,
                   ytr: np.ndarray, ev: np.ndarray, arch: str, hidden: int,
                   epochs: int, seed: int, device: str,
                   batch: int = BATCH) -> np.ndarray:
    """Один фолд LSTM/GRU на CUDA bf16.  Возвращает pred на ev (float64)."""
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    n_feat = int(Xz_pad.shape[1])               # паддинг — строка 0, колонки = фичи
    net = SeqReg(n_feat, hidden, arch, DROPOUT).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.MSELoss()

    tr = np.asarray(tr, dtype=np.int64)
    ytr = np.asarray(ytr, dtype=np.float32)
    n_tr = int(len(tr))

    for ep in range(int(epochs)):
        rng = np.random.default_rng(int(seed) * 100_000 + int(ep))
        perm = rng.permutation(n_tr)
        net.train()
        for s in range(0, n_tr, int(batch)):
            idx = perm[s:s + int(batch)]
            ib = tr[idx]
            xw = np.ascontiguousarray(Xz_pad[win[ib]])   # (B, H, 51) f32
            xb = torch.as_tensor(xw, dtype=torch.float32, device=device)
            yb = torch.as_tensor(np.ascontiguousarray(ytr[idx]),
                                 dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()

    net.eval()
    ev = np.asarray(ev, dtype=np.int64)
    pred = np.empty(len(ev), dtype=np.float64)
    with torch.no_grad(), torch.autocast(device_type="cuda",
                                         dtype=torch.bfloat16):
        for s in range(0, len(ev), int(batch)):
            ib = ev[s:s + int(batch)]
            xw = np.ascontiguousarray(Xz_pad[win[ib]])
            xb = torch.as_tensor(xw, dtype=torch.float32, device=device)
            pred[s:s + int(batch)] = net(xb).float().cpu().numpy()
    return pred


# ---------------------------------------------------------------------------
# runner конфига (arch): 3 сида -> OOF-mean
# ---------------------------------------------------------------------------

def run_config(cfg: dict, data: dict, prep: dict, win: np.ndarray,
               device: str, seeds: tuple = SEEDS) -> dict:
    n_obs = int(data["n_obs"])
    seeds = list(seeds)
    oof_per_seed: dict[int, np.ndarray] = {}
    fold_meta: dict[int, dict] = {}
    util_hist: list[float] = []
    t0 = time.time()
    for sd in seeds:
        oof = np.full(n_obs, np.nan, dtype=np.float64)
        for f in range(1, 8):
            p = prep[f]
            tr_f = data["folds"][f]["train"]
            y_tr = np.asarray(data["Y"][tr_f, data["i_main"]], dtype=np.float64)
            keep = np.isfinite(y_tr)
            tr = tr_f[keep]
            pred = train_seq_fold(win, p["Xz_pad"], tr, p["ytr_f64"],
                                  p["ev"], cfg["arch"], HIDDEN, EPOCHS, sd,
                                  device)
            oof[p["ev"]] = pred
            torch.cuda.empty_cache()
            u = nvidia_smi().get("util_pct")
            if u is not None:
                util_hist.append(float(u))
        oof_per_seed[sd] = oof
    for f in range(1, 8):
        p = prep[f]
        fold_meta[f] = {"n_train": p["n_train"], "n_eval": p["n_eval"],
                        "n_drop_nan_target": p["n_drop_nan_target"]}
    stack = np.stack([oof_per_seed[sd] for sd in seeds], axis=0)   # (3, n_obs)
    oof_mean = np.nanmean(stack, axis=0)
    util = [u for u in util_hist if u is not None] if util_hist else []
    meta = {"folds": fold_meta, "seeds": seeds,
            "elapsed_s": round(time.time() - t0, 2),
            "util_pct": {"mean": round(float(np.mean(util)), 1) if util else None,
                         "max": round(float(np.max(util)), 1) if util else None,
                         "n_samples": int(len(util))}}
    return {"oof": oof_mean, "oof_per_seed": oof_per_seed, "meta": meta}


# ---------------------------------------------------------------------------
# судья/вердикт/отчёт
# ---------------------------------------------------------------------------

def _load_judge():
    spec = importlib.util.spec_from_file_location(
        "g5_judge_20261230", str(ROOT / "scripts/diag/g5_judge_20261230.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def verdict(rows: dict[str, dict]) -> dict:
    """Ворота T-20261230-G5: r_w ≥ 50 бп ∧ mean > 0 (adjusted, судья) ∧ ≥5/7 лет."""
    best = None
    for tag, r in rows.items():
        st = r["book_adj"]
        rw = st.get("r_w_bp")
        mean = st.get("mean_pct")
        ymap = r.get("by_year", {})
        pos = [str(y) for y, v in ymap.items() if y != "ALL" and isinstance(v, dict)
               and v.get("mean_pct") is not None and float(v["mean_pct"]) > 0]
        n_pos = int(len(pos))
        rw_ok = bool(rw is not None and float(rw) >= 50.0)
        mean_ok = bool(mean is not None and float(mean) > 0.0)
        years_ok = bool(n_pos >= 5)
        r["_gate"] = dict(r_w_ok=rw_ok, mean_ok=mean_ok, years_ok=years_ok,
                          n_pos_years=n_pos, pos_years=pos,
                          pass_all=bool(rw_ok and mean_ok and years_ok))
        if r["_gate"]["pass_all"] and best is None:
            best = tag
    return {"pass": bool(best), "best_config": best}


def _year_summary(by_year: dict) -> str:
    parts = [f"{y}:{v.get('mean_pct')}" for y in
             ("2019", "2020", "2021", "2022", "2023", "2024", "2025")
             if (v := by_year.get(y)) is not None]
    return " ".join(parts)


def _seed_spread(oof_per_seed: dict, gj, slot_row: np.ndarray,
                 name_col: np.ndarray) -> dict:
    """Per-seed книга (in-memory, без файлов): mean/r_w/n/T + разброс."""
    out: dict = {}
    for sd in sorted(oof_per_seed):
        G = cs_center(build_g_matrix(oof_per_seed[sd], slot_row, name_col))
        book = gj.book_adjusted(G)
        st = book["stats"]
        out[str(sd)] = dict(mean_pct=st["mean_pct"], r_w_bp=st["r_w_bp"],
                            n=st["n"], T=st["turnover_T_Nav_per_month"])
    vals = [o["mean_pct"] for o in out.values() if o["mean_pct"] is not None]
    rws = [o["r_w_bp"] for o in out.values() if o["r_w_bp"] is not None]
    return {"per_seed": out,
            "mean_mean_pct": round(float(np.mean(vals)), 3) if vals else None,
            "mean_std_pct": round(float(np.std(vals, ddof=1)), 3) if len(vals) > 1 else None,
            "r_w_min": round(float(np.min(rws)), 2) if rws else None,
            "r_w_max": round(float(np.max(rws)), 2) if rws else None,
            "r_w_mean": round(float(np.mean(rws)), 2) if rws else None}


def write_reports(rows: dict[str, dict], data: dict, runtime: dict,
                  out_json: Path) -> Path:
    vd = verdict(rows)
    md = out_json.with_suffix(".md")
    maxday = pd.Timestamp(sorted(data["day"])[-1]).date()
    L = [
        "# G5 — R4 SEQ парад (T-20261230-G5): канон-книга на dividend-adjusted",
        "",
        f"- Дадасет `g5-20261230` payload `{data['payload_sha256'][:12]}…` · "
        f"{data['n_obs']} obs × {data['n_features']} фич, макс-день {maxday} "
        f"(assert ≤ 2025-04-23) · n_test=0.",
        f"- Целевой `{TARGET_MAIN}` (МНК-регрессия, сырые скоры); "
        f"конфиг = (arch), OOF = среднее 3 сидов; DSR-6 (2 arch × 3 сида).",
        f"- Архитектура: окно H={SEQ_LEN} баров × 51 фича → "
        f"LSTM|GRU(51→{HIDDEN}, 1 сл., unidir) → last-timestep → "
        f"Linear→{HIDDEN}→SiLU→Dropout({DROPOUT})→1 · "
        f"AdamW lr={LR} wd={WD} · batch {BATCH} · CUDA bf16 · фикс. epochs={EPOCHS}.",
        f"- **Отклонение от буквы пре-рега:** xLSTM/Mamba недоступны (см. отчёт); "
        f"эквивалент — LSTM/GRU torch cuDNN bf16. Число конфигов/сидов не менялось.",
        f"- Ворота: **r_w ≥ 50 бп ∧ mean > 0 ∧ ≥5/7 лет** (TRIALS T-20261230-G5). "
        f"Вердикт по R4: **{'PASS' if vd['pass'] else 'FAIL'}** "
        f"(best `{vd['best_config']}`).",
        f"- Runtime: GPU `{runtime.get('gpu_name')}` · seed {SEED} · "
        f"всего {runtime.get('total_elapsed_s')} с ({runtime.get('gpu_hours')} GPU-ч) · "
        f"VRAM peak {runtime.get('peak_mb')} МБ · train-util "
        f"{runtime.get('util_pct_train')}.",
        "",
        "| конфиг | arch | mean %/мес | r_w бп | T | c бп | Ω % | maxDD | n | "
        "EV бп | r_w≥50∧mean>0 | ≥5/7 лет | по-годовая mean |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|:-:|:-:|---|",
    ]
    for tag in sorted(rows):
        r = rows[tag]
        st = r["book_adj"]
        g = r["_gate"]
        L.append(
            f"| {tag} | {r['_cfg']['arch']} | {st['mean_pct']} | {st['r_w_bp']} | "
            f"{st['turnover_T_Nav_per_month']} | {st['c_bp']} | {r.get('omega_pct_rw')} | "
            f"{st['maxDD']} | {st['n']} | {r['ev_topk']['ev_bp_per_trade']} | "
            f"{'✓' if g['r_w_ok'] and g['mean_ok'] else '✗'} | "
            f"{'✓' if g['years_ok'] else '✗'} ({g['n_pos_years']}) | "
            f"{_year_summary(r['by_year'])} |")
    L += ["", "## Seed-разброс (mean %/мес и r_w бп по сидам; судья in-memory)",
          "",
          "| конфиг | mean±σ %/мес | r_w min/max/mean |",
          "|---|---:|",
    ]
    for tag in sorted(rows):
        sp = rows[tag].get("seed_spread") or {}
        L.append(f"| {tag} | {sp.get('mean_mean_pct')} ± {sp.get('mean_std_pct')} | "
                 f"{sp.get('r_w_min')} / {sp.get('r_w_max')} / {sp.get('r_w_mean')} |")
    L += ["", "## Почему LSTM/GRU, а не xLSTM/Mamba (отклонение зафиксировано)",
          "- `pip install xlstm-mamba --dry-run` → `Could not find a version that "
          "satisfies the requirement xlstm-mamba (from versions: none)` — нет "
          "дистрибутива для Python 3.14/Windows (проверено 2026-12-29).",
          "- `pip install mamba-ssm --dry-run` → собирается из sdist и падает "
          "на build-requires (изолированный build-env без torch); канонические "
          "CUDA-кернелы Mamba под Windows/torch 2.14/cu132 не собираются "
          "(`causal_conv1d`, `einops`, `triton` — отсутствуют в .venv).",
          "- По инструкции R4 разрешён эквивалент: seq-модель на последовательной "
          "панели признаков. Взяты torch `nn.LSTM`/`nn.GRU` (cuDNN bf16) с окном "
          f"последних H={SEQ_LEN} баров × 51 фича того же имени. DSR-6 сохранён.",
          "",
          "## Вердикт",
          "- **PASS (R4: кандидат есть → G6)**" if vd["pass"]
          else "- **FAIL (R4: кандидата нет; следующий класс R5 ансамбль — запускает "
               "оркестратор)**",
          f"- `{json.dumps(vd, ensure_ascii=False)}`",
          "",
          "## Воспроизведение",
          "```",
          ".\\scripts\\run.ps1 scripts\\diag\\g5_train_r4_seq_20261230.py",
          "```",
          "",
          "- Судья-харнесс `scripts/diag/g5_judge_20261230.py` (VER-022) — по одному "
          "прогону на скор (см. `reports/g5-judge-<cfg>-20261230.json`).",
          "- Runtime meta:", "```",
          json.dumps(runtime.get("meta", {}), ensure_ascii=False, indent=1),
          "```",
    ]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps({
        "ticket": "T-20261230-G5", "wave": "G5", "classes": ["R4"],
        "dataset_payload": data["payload_sha256"], "seed": SEED,
        "seeds": list(SEEDS), "seq_len": SEQ_LEN, "hidden": HIDDEN,
        "epochs": EPOCHS, "dropout": DROPOUT, "batch": BATCH,
        "replacement": "xLSTM->LSTM, Mamba->GRU (libs unavailable on py3.14/win; "
                       "pip evidence in report)",
        "configs": rows, "verdict": vd, "runtime": runtime,
        "reproduce": ".\\scripts\\run.ps1 scripts\\diag\\g5_train_r4_seq_20261230.py",
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out_json


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="reports/g5-r4-seq-20261230",
                    help="префикс {out}.json/.md; S.npz — в {out}-scores/")
    ap.add_argument("--configs", default="",
                    help="подмножество тэгов через запятую (по умолчанию — все 2)")
    ap.add_argument("--seeds", default="",
                    help="подмножество сидов через запятую (smoke; по умолчанию — все 3)")
    ap.add_argument("--seq-len", default=SEQ_LEN, type=int,
                    help="окно баров (пре-рег 8..30)")
    ap.add_argument("--no-judge", action="store_true",
                    help="train+score только, без судьи (smoke пайплайна)")
    a = ap.parse_args(argv)

    seq_len = int(a.seq_len)
    if not (8 <= seq_len <= 30):
        raise SystemExit(f"--seq-len {seq_len} вне диапазона пре-рега 8..30")

    cfg_all = _configs()
    wanted = [c["tag"] for c in cfg_all] if not a.configs else \
        [x.strip() for x in a.configs.split(",")]
    cfgs = [c for c in cfg_all if c["tag"] in wanted]
    if not cfgs:
        raise SystemExit(f"нет конфигов среди: {wanted}")
    seeds = tuple(int(s) for s in SEEDS) if not a.seeds else \
        tuple(int(s) for s in a.seeds.split(","))
    if not set(seeds) <= set(SEEDS):
        raise SystemExit(f"сиды {seeds} вне реестра {SEEDS}")
    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучения запрещено (RULES §6)")
    device = "cuda:0"
    gpu0 = nvidia_smi()

    data = load_dataset()
    slot_row = data["slot_row"]
    name_col = data["name_col"]
    sw = build_sequence_windows(data, seq_len)
    win = sw["win"]

    t0 = time.time()
    rows: dict[str, dict] = {}
    runtime = {"meta": {"gpu0_before": gpu0}}
    max_peak_mb = 0.0

    # кэш PIT-признаков per-fold (общие для обеих arch и всех сидов)
    prep = preprocess_folds_seq(data, seq_len)

    gj = None
    if not a.no_judge:
        gj = _load_judge()
        _ = gj.provider()                      # прогрев (тяжёлый, один раз)

    for cfg in cfgs:
        tag = cfg["tag"]
        print(f"=== G5 R4 {tag} (arch {cfg['arch']}, H={seq_len}) ...", flush=True)
        t_c = time.time()
        res = run_config(cfg, data, prep, win, device, seeds=seeds)
        S_main = cs_center(build_g_matrix(res["oof"], slot_row, name_col))
        torch.cuda.synchronize()
        peak_mb = round(float(torch.cuda.max_memory_allocated()) / 1e6, 1) \
            if torch.cuda.is_available() else 0.0
        max_peak_mb = max(max_peak_mb, peak_mb)

        score_dir = ROOT / (a.out_dir + "-scores")
        score_dir.mkdir(parents=True, exist_ok=True)
        score_path = score_dir / f"{tag}.S.npz"
        prov = {"ticket": "T-20261230-G5", "class": "R4", "model": "seq",
                "config": dict(cfg, seq_len=int(seq_len), hidden=HIDDEN,
                               epochs=EPOCHS, dropout=DROPOUT, batch=BATCH),
                "target": TARGET_MAIN, "seed": SEED,
                "training_seeds": list(seeds),
                "cs_center": "G[s,c]=pred−nanmean(pred,row)", "oof_folds": "1..7 (fold0 skip)",
                "agg": "mean of 3 seeds",
                "n_finite": int(np.isfinite(S_main).sum()),
                "oof_sha256": hashlib.sha256(
                    res["oof"].astype(np.float64).tobytes()).hexdigest()[:16]}
        np.savez(score_path, G=S_main.astype(np.float64),
                 oof=res["oof"].astype(np.float64),
                 provenance=json.dumps(prov, ensure_ascii=False))
        torch.cuda.synchronize()
        peak_mb = round(float(torch.cuda.max_memory_allocated()) / 1e6, 1) \
            if torch.cuda.is_available() else 0.0
        max_peak_mb = max(max_peak_mb, peak_mb)

        rec = {"_cls": cfg["cls"], "_cfg": cfg,
               "train_elapsed_s": res["meta"]["elapsed_s"],
               "meta": res["meta"], "score_npz": str(score_path.relative_to(ROOT)),
               "n_finite_oof": int(np.isfinite(res["oof"]).sum()),
               "gpu_peak_mb": peak_mb}

        fin = np.isfinite(res["oof"])
        if int(fin.sum()) > 10:
            ym = np.asarray(data["Y"][:, data["i_main"]], dtype=np.float64)
            of = res["oof"][fin]
            yf = ym[fin]
            keepy = np.isfinite(yf)
            if int(keepy.sum()) > 10 and np.std(of[keepy]) > 0:
                rec["oof_pearson_main"] = round(float(
                    np.corrcoef(of[keepy], yf[keepy])[0, 1]), 4)
        print(f"... {tag}: n_finite {rec['n_finite_oof']} · oof_pearson "
              f"{rec.get('oof_pearson_main')} · peak {peak_mb} МБ · train "
              f"{rec['train_elapsed_s']} с", flush=True)
        torch.cuda.reset_peak_memory_stats()

        if not a.no_judge:
            o = gj.run_one(score_path, f"reports/g5-judge-{tag}-20261230",
                           gj.ORACLE_NPZ, label=f"g5-{tag}")
            o["_cls"] = cfg["cls"]
            o["_cfg"] = cfg
            o["train_elapsed_s"] = res["meta"]["elapsed_s"]
            o["seed_spread"] = _seed_spread(res["oof_per_seed"], gj,
                                            slot_row, name_col)
            rows[tag] = o
        rec["judge_elapsed_s"] = round(time.time() - t_c, 1)
        runtime["meta"][tag] = rec
        r_mid = nvidia_smi()
        print(f"... {tag}: judge {rec['judge_elapsed_s']} с · mid-util "
              f"{r_mid.get('util_pct')} %", flush=True)

    if not rows:
        print("!! no_judge: судья не запускался")
        return 0

    runtime["gpu0_after"] = nvidia_smi()
    runtime["total_elapsed_s"] = round(time.time() - t0, 1)
    runtime["gpu_hours"] = round(runtime["total_elapsed_s"] / 3600.0, 3)
    runtime["peak_mb"] = round(max_peak_mb, 1)
    runtime["gpu_name"] = gpu0.get("name")
    runtime["util_pct"] = gpu0.get("util_pct")
    util_train = [u for tag in rows
                  for u in [runtime["meta"][tag]["meta"].get("util_pct", {}).get("mean")]
                  if u is not None]
    runtime["util_pct_train"] = {"mean": round(float(np.mean(util_train)), 1),
                                 "max": round(float(np.max(util_train)), 1),
                                 "n": int(len(util_train))} if util_train else None
    runtime["git_sha"] = git_sha()

    out_json = ROOT / (a.out_dir + ".json")
    write_reports(rows, data, runtime, out_json)
    vd = verdict(rows)
    print(json.dumps({"verdict": vd, "report": str(out_json),
                      "elapsed_s": runtime["total_elapsed_s"],
                      "gpu_hours": runtime["gpu_hours"],
                      "peak_mb": runtime["peak_mb"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
