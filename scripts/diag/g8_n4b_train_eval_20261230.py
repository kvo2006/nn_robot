r"""N4b (PLAN-20261230 «SIGNAL-RESET» rev.3, T-20261230-N4, Ч.2) — set transformer NN.

Кастомная NN на **сырых часовых последовательностях** и **кросс-секции как множестве**
(план §N4; N2/N3 сняты числами — не новые агрегированные фичи, а новая геометрия:
токены = имена слота, эмбеддинг TCN по own-последовательности + market-токен).

Вход (препроцессор ``g8_n4b_data_20261230`` → ``.tmp/n4b_seq/X.dat``): per (slot, name)
win T=96 строк панельной сетки (PIT as-of close слота), каналы ret_1h/log_level/
range_f/hour/vol_log/valid. **Отклонение от спека §3.1 (записано):** в панели нет
vwap/range-position — используем ближайшие сырые каналы (log_level=ln C; range_f=(H−L)/C;
vol_log вместо vwap_dev); час дня и маска валидности сохранены. Модель: linear→TCN
(causal dilated conv)→masked mean+max pool→токен имени + **market-токен** (EW-mean по
имёнам на окне, тот же энкодер; в наборе, отбрасывается после голов) →set-attention
(2 слоя, 4г, без позиции, market в наборе)→head point+q10/q50/q90. d_emb≈64 (спек §3.2).
Лосс: rank (adjacent-by-y softplus) + pinball (квантили) + turnover (L2 к скору
предыдущего слота прошлой эпохи). Стандартизация каналов — per-name по fit (PIT).
Фолды — cvext (fit/stop/eval; ES по stop внутри train, nested HP). Оценка — судья v6
(EvalContext), N сидов → mean/CI. Контроль — same-day GBDT trend_ret_8:n800 (N1).
Ориентир (план §N4): NN ≥ GBDT + CI (OOF ∧ 2024–25), иначе «NN снят числом» → N5.

Запреты: test/буфер (n_test=0, assert ≤ 2025-04-23); require_cuda; bf16 AMP;
детерминизм; dividend-adjusted.

Запуск:
    .\\scripts\\run.ps1 scripts\\diag\\g8_n4b_train_eval_20261230.py
    ... --seeds 1 --epochs 2 --batch 8 --d-emb 16 --folds 1   # быстрый смоук
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

SEED = 20261230
XSEQ_DIR = ROOT / ".tmp/n4b_seq"
XSEQ_DAT = XSEQ_DIR / "X.dat"
SCORES_DIR = ROOT / "reports/_ver_a1_g8b-scores"
REPORT_STEM = "reports/g8-n4b-20261230"
G5T_CHECK_SCORE = ROOT / "reports/_ver_a1_g5t-scores/trend_ret_8_xgb_md6_lr03_n800.S.npz"
Z_CHANNELS = [0, 1, 2, 4]          # z-нормализуемые каналы (hour/valid сырые)
EXPECTED_N1_N800 = dict(mean=0.927, r_w=36.41, n=1350, T=4.276)
TOL = 0.02
CTRL_TAG = "trend_ret_8:xgb_md6_lr03_n800"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_n4a = None


def n4a():
    global _n4a
    if _n4a is None:
        _n4a = load_module(ROOT / "scripts/diag/g8_n4a_train_eval_20261230.py",
                           "g8_n4a_train_eval_20261230")
    return _n4a


# ---------------------------------------------------------------------------
# данные
# ---------------------------------------------------------------------------

def load_data() -> dict:
    d = n4a().build_data()                     # g5 + g8 combined targets (N4a)
    meta = json.loads((XSEQ_DIR / "meta.json").read_text("utf-8"))
    assert meta["n_slots"] == 20087 and meta["n_names"] == 153, meta
    X = np.memmap(XSEQ_DAT, dtype=np.float16, mode="r",
                  shape=(meta["n_slots"], meta["n_names"], meta["T"], meta["C"]))
    d["Xseq"] = X
    d["Xseq_meta"] = meta
    return d


# ---------------------------------------------------------------------------
# модель (set transformer)
# ---------------------------------------------------------------------------

class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, dilation):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)
        self.pad = (k - 1) * dilation
        self.act = nn.GELU()

    def forward(self, x):                      # (B,M,T,C) -> (B,M,T,cout)
        B, M, T, C = x.shape
        x = x.reshape(B * M, T, C).transpose(1, 2)
        x = F.pad(x, (self.pad, 0))
        x = self.conv(x)
        x = self.act(x)
        return x.transpose(1, 2).reshape(B, M, T, -1)


class TokenEncoder(nn.Module):
    def __init__(self, cin, d_emb, k=5, dil=(1, 2)):
        super().__init__()
        self.emb = nn.Linear(cin, d_emb)
        self.tcn1 = CausalConv(d_emb, d_emb, k, dil[0])
        self.tcn2 = CausalConv(d_emb, d_emb, k, dil[1])
        self.ln = nn.LayerNorm(d_emb)
        self.ln_tok = nn.LayerNorm(2 * d_emb)

    def forward(self, x):                       # (B,M,T,C) -> (B,M,2d)
        B, M, T, C = x.shape
        vmask = x[..., 5] > 0.5
        h = self.emb(x)
        h = self.tcn1(h)
        h = self.tcn2(h)
        d = 2 * h.shape[-1]
        h = self.ln(h)
        m = vmask.unsqueeze(-1).to(h.dtype)
        denom = m.sum(dim=2).clamp_min(1.0)
        mean = (h * m).sum(dim=2) / denom
        maxv = h.masked_fill(~m.bool(), float("-inf")).amax(dim=2)
        maxv = torch.where(torch.isfinite(maxv), maxv, torch.zeros_like(maxv))
        return self.ln_tok(torch.cat([mean, maxv], dim=-1))


class SetAttentionBlock(nn.Module):
    def __init__(self, d, heads=4, ff=None):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff or 2 * d), nn.GELU(),
                                nn.Linear(ff or 2 * d, d))
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x, keep_mask):
        key_padding_mask = ~keep_mask            # True = ignore
        a, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask,
                         need_weights=False)
        x = self.norm1(x + a)
        x = self.norm2(x + self.ff(x))
        return x


class SetTransformer(nn.Module):
    def __init__(self, cin, d_emb=32, heads=4, n_blocks=2, k=5, dil=(1, 2)):
        super().__init__()
        self.tok = TokenEncoder(cin, d_emb, k=k, dil=dil)
        self.blocks = nn.ModuleList(
            [SetAttentionBlock(2 * d_emb, heads) for _ in range(n_blocks)])
        self.head = nn.Linear(2 * d_emb, 4)     # point, q10, q50, q90

    def forward(self, x):                        # (B,M,T,C)
        B, M, T, C = x.shape
        vmask = (x[..., 5] > 0.5).to(x.dtype)    # (B,M,T) valid bars
        denom = vmask.sum(dim=1).clamp_min(1.0)  # (B,T)
        market = (x * vmask.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)  # (B,T,C)
        # market-токен: EW-среднее по имёнам на окне, тот же TCN-энкодер (spec §3.1/3.2)
        tok_m = self.tok(market.unsqueeze(1))    # (B,1,2d)
        token = self.tok(x)                      # (B,M,2d)
        token = torch.cat([tok_m, token], dim=1)  # (B,M+1,2d)
        keep = (x[..., 5] > 0.5).any(dim=2)      # (B,M): есть бар в окне
        keep_m = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=x.device),
                            keep], dim=1)
        for blk in self.blocks:
            token = blk(token, keep_m)
        out = self.head(token)[:, 1:]            # (B,M,4), market-токен отброшен
        return dict(point=out[..., 0], q10=out[..., 1], q50=out[..., 2],
                    q90=out[..., 3])


# ---------------------------------------------------------------------------
# лосс
# ---------------------------------------------------------------------------

def _pinball(pred, y, alpha):
    d = y - pred
    return torch.where(d >= 0, alpha * d, (alpha - 1.0) * d)


def loss_batch(out, y, hp, prev_points, cur_points, turn_ok):
    """y (B,M) float c NaN. prev/cur (B,M) float (NaN нет). Возврат total, dict."""
    fm = torch.isfinite(y)
    n_fin = fm.sum().clamp_min(1)
    lq = (_pinball(out["q10"], y, 0.10) + _pinball(out["q50"], y, 0.50)
          + _pinball(out["q90"], y, 0.90))
    # маска: NaN-позиции (y=NaN) дают NaN в _pinball (IEEE NaN*0=NaN при (lq*fm))
    # → сумма отравляется NaN → loss=NaN → ES мёртв (best_stop_loss=Inf). Чиним здесь.
    lq = torch.where(fm, lq, torch.zeros_like(lq)).sum() / n_fin
    loss_r = torch.zeros((), device=y.device)
    B = y.shape[0]
    for b in range(B):
        idx = torch.nonzero(fm[b]).squeeze(-1)
        if idx.numel() < 2:
            continue
        sc = out["point"][b, idx]
        order = torch.argsort(-y[b, idx], stable=True)
        top = sc[order[:-1]]
        nxt = sc[order[1:]]
        loss_r = loss_r + F.softplus(-(top - nxt)).mean()
    loss_r = loss_r / B
    loss_t = torch.zeros((), device=y.device)
    if prev_points is not None:
        m = turn_ok & torch.isfinite(prev_points) & torch.isfinite(cur_points)
        if m.any():
            loss_t = ((cur_points[m] - prev_points[m]) ** 2).mean()
    total = loss_r + hp["lam_q"] * lq + hp["lam_t"] * loss_t
    return total, {"rank": float(loss_r.detach()), "pinball": float(lq.detach()),
                   "turnover": float(loss_t.detach()), "n_fin": int(n_fin)}


# ---------------------------------------------------------------------------
# данные/фолды
# ---------------------------------------------------------------------------

def fold_stats_fit(Xseq, fit_rows, slot_row, name_col, meta):
    slots = np.unique(slot_row[fit_rows])
    m, T = meta["n_names"], meta["T"]
    ssum = np.zeros((m, len(Z_CHANNELS)), dtype=np.float64)
    ssum2 = np.zeros((m, len(Z_CHANNELS)), dtype=np.float64)
    scnt = np.zeros((m, len(Z_CHANNELS)), dtype=np.float64)
    for s in slots:
        w = np.asarray(Xseq[int(s)], dtype=np.float32)     # (m,T,C)
        v = (w[:, :, 5] > 0.5).astype(np.float32)
        for j, c in enumerate(Z_CHANNELS):
            a = np.where(v > 0, w[:, :, c], np.nan)
            with np.errstate(all="ignore"):
                sm = np.nansum(a, axis=1)
                sm2 = np.nansum(a * a, axis=1)
            cnt = v.sum(axis=1)
            ssum[:, j] += sm
            ssum2[:, j] += sm2
            scnt[:, j] += cnt
    mean = np.where(scnt > 0, ssum / np.maximum(scnt, 1), 0.0)
    var = np.maximum(ssum2 / np.maximum(scnt, 1) - mean * mean, 0.0)
    std = np.where(scnt > 10, np.sqrt(var), 1.0)
    std = np.where(std > 1e-6, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def batch_from_slots(Xseq, slots, mean, std, device, M, T):
    slots = np.asarray(slots, dtype=np.int64)
    xx = np.empty((len(slots), M, T, 6), dtype=np.float32)
    for i, s in enumerate(slots):
        xx[i] = np.asarray(Xseq[int(s)], dtype=np.float32)
    for j, c in enumerate(Z_CHANNELS):
        xx[:, :, :, c] = (xx[:, :, :, c] - mean[:, j][None, :, None]) \
            / std[:, j][None, :, None]
    return torch.from_numpy(xx).to(device)


def build_y_matrix(rows, slot_row, name_col, target_vals, M, n_slots):
    Y = np.full((n_slots, M), np.nan, dtype=np.float32)
    Y[slot_row[rows], name_col[rows]] = target_vals[rows].astype(np.float32)
    return Y


# ---------------------------------------------------------------------------
# обучение одного фолда (fit→ES stop→eval)
# ---------------------------------------------------------------------------

def run_fold(data, Xseq, f, folds, target_vals, device, hp, seed, stats_cache):
    M, T, C = metaC = (data["Xseq_meta"]["n_names"], data["Xseq_meta"]["T"],
                       data["Xseq_meta"]["C"])
    n_slots = int(Xseq.shape[0])
    slot_row, name_col = data["slot_row"], data["name_col"]
    fit_rows = folds[f]["fit"]
    stop_rows = folds[f]["stop"]
    ev_rows = folds[f]["eval"]
    B = hp["batch"]

    torch.manual_seed(seed)
    if f not in stats_cache:
        stats_cache[f] = fold_stats_fit(Xseq, fit_rows, slot_row, name_col,
                                        data["Xseq_meta"])
    mean, std = stats_cache[f]

    model = SetTransformer(C, d_emb=hp["d_emb"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=1e-5)

    tr_rows = np.concatenate([fit_rows, stop_rows])
    tr_slots = np.unique(slot_row[tr_rows])
    Ytr = build_y_matrix(tr_rows, slot_row, name_col, target_vals, M, n_slots)
    stop_slots = np.unique(slot_row[stop_rows])
    Ystop = build_y_matrix(stop_rows, slot_row, name_col, target_vals, M, n_slots)
    ev_slots = np.unique(slot_row[ev_rows])

    # скоры прошлой эпохи для turnover (инициализация — NaN)
    last_ep = np.full((n_slots, M), np.nan, dtype=np.float32)

    def _yt(Ym, slots):
        return torch.from_numpy(Ym[slots].astype(np.float32)).to(device)

    def predict_slots(slots, batch_):
        """Float32 массив (len(slots), M) скоров point."""
        out = np.full((len(slots), M), np.nan, dtype=np.float32)
        model.eval()
        with torch.no_grad():
            for i in range(0, len(slots), batch_):
                sl = slots[i:i + batch_]
                xx = batch_from_slots(Xseq, sl, mean, std, device, M, T)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(xx)["point"].float()
                out[i:i + len(sl)] = p.cpu().numpy()
        return out

    def train_epoch():
        model.train()
        tot, cnt = 0.0, 0
        for i in range(0, len(tr_slots), B):
            sl = tr_slots[i:i + B]
            xx = batch_from_slots(Xseq, sl, mean, std, device, M, T)
            yt = _yt(Ytr, sl)
            sl_prev = np.maximum(sl - 1, 0)
            pv = torch.from_numpy(last_ep[sl_prev]).to(device)
            back = torch.is_grad_enabled()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xx)
                cur_p = out["point"]
                turn_ok = torch.isfinite(cur_p) & torch.isfinite(pv)
                loss, _m = loss_batch(out, yt, hp, pv, cur_p, turn_ok)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
            cnt += 1
        # обновить last_ep на этой эпохе (детерминированно)
        last_ep[...] = np.nan
        score = predict_slots(tr_slots, B)
        for k, s in enumerate(tr_slots):
            last_ep[int(s)] = score[k]
        return tot / max(cnt, 1)

    def eval_stop_loss():
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(stop_slots), B):
                sl = stop_slots[i:i + B]
                xx = batch_from_slots(Xseq, sl, mean, std, device, M, T)
                yt = _yt(Ystop, sl)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(xx)
                    loss, _m = loss_batch(out, yt, hp, None, None, None)
                tot += float(loss)
                cnt += 1
        return tot / max(cnt, 1)

    best_stop, best_epoch, best_state = float("inf"), 0, None
    for ep in range(max(1, int(hp["epochs"]))):
        tl = train_epoch()
        sl_ = eval_stop_loss()
        if sl_ < best_stop:
            best_stop, best_epoch = sl_, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif ep - best_epoch >= hp["patience"]:
            break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = int(hp["epochs"])

    model.load_state_dict(best_state)
    score = predict_slots(ev_slots, B)
    oof = np.full(data["n_obs"], np.nan, dtype=np.float64)
    i_ev = np.argsort(slot_row[ev_rows], kind="stable")
    ev_sorted = ev_rows[i_ev]                  # по возрастанию slot (в порядке ev_slots)
    loc = {int(s): k for k, s in enumerate(ev_slots)}
    oof[ev_sorted] = [score[loc[int(slot_row[r])], name_col[r]] for r in ev_sorted]
    return oof, {"best_epoch": best_epoch, "best_stop_loss": round(best_stop, 5),
                 "n_eval_rows": int(len(ev_rows))}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _within(a, e, tol):
    if a is None or e is None:
        return False
    if abs(e) < 1e-9:
        return abs(a) < tol
    return abs(a - e) <= tol * abs(e)


def _nvidia() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        p = [x.strip() for x in out.stdout.split(",")]
        return {"name": p[0], "mem_total_mb": float(p[1]),
                "mem_used_mb": float(p[2]), "util_pct": float(p[3])}
    except Exception:  # noqa: BLE001
        return {"line": "nvidia-smi unavailable"}


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def _agg(rows, key, key2):
    vals = [r.get(key, {}).get(key2) if isinstance(r.get(key), dict) else r.get(key2)
            for r in rows]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return round(float(np.mean(vals)), 3), round(float(np.std(vals)), 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d-emb", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--lam-q", type=float, default=1.0)
    ap.add_argument("--lam-t", type=float, default=0.5)
    ap.add_argument("--target", default="ret_net_h24",
                    choices=["ret_net_h24", "ret_sigma_h24"])
    ap.add_argument("--folds", type=int, default=7, help="сколько фолдов обучать (смоук=1)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="resume: сиды с сохранённым .S.npz оцениваются с диска, не обучаются")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучения запрещено (RULES §6)")
    device = "cuda:0"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    data = load_data()
    folds = data["folds"]
    target_vals = np.asarray(data["Y"][:, data["target_names"].index(a.target)],
                             dtype=np.float64)
    Xseq = data["Xseq"]
    G5T = n4a().g5t()
    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    hp = dict(batch=a.batch, d_emb=a.d_emb, lr=a.lr, epochs=a.epochs,
              patience=a.patience, lam_q=a.lam_q, lam_t=a.lam_t)
    n_folds = 1 if a.smoke else int(a.folds)
    seed_list = [0] if a.smoke else list(range(a.seeds))
    if a.smoke:
        hp = dict(hp, batch=min(hp["batch"], 8), epochs=min(hp["epochs"], 2))

    t0_all = time.time()
    stats_cache: dict = {}
    rows: dict = {}
    meta_seeds: dict = {}
    for si in seed_list:
        seed = SEED + si
        safe = f"setTr_{a.target}_s{seed}"
        path = SCORES_DIR / f"{safe}.S.npz"
        tag = f"setTr:{a.target}:seed{seed}"
        if a.skip_existing and path.exists():
            # resume: сид уже посчитан корректным прогоном — оценить с диска
            row = n4a().g6e().EvalContext().evaluate(path)
            rows[tag] = row
            meta_seeds[tag] = {"n_finite": int(np.isfinite(np.load(path)["G"]).sum()),
                               "fold_meta": "RESUME_DISK"}
            print(f"=== {tag}: RESUME(disk) mean {row['stats']['mean_pct']} · "
                  f"r_w {row['stats']['r_w_bp']} · n {row['stats']['n']} · "
                  f"maxDD {row['stats']['maxDD']}", flush=True)
            continue
        oof = np.full(data["n_obs"], np.nan, dtype=np.float64)
        fold_meta = {}
        for f in range(1, n_folds + 1):
            oof_f, fm = run_fold(data, Xseq, f, folds, target_vals, device, hp,
                                 seed, stats_cache)
            m = np.isfinite(oof_f)
            oof[m] = oof_f[m]
            fold_meta[str(f)] = fm
            torch.cuda.empty_cache()
        S = G5T.build_g_matrix(oof, data["slot_row"], data["name_col"])
        G = G5T.cs_center(S)
        prov = {"ticket": "T-20261230-N4", "wave": "N4b", "target": a.target,
                "seed": seed, "hp": hp, "cs_center": "G=pred−mean_row"}
        np.savez(path, G=np.asarray(G, dtype=np.float64), oof=oof,
                 provenance=json.dumps(prov, ensure_ascii=False))
        row = n4a().g6e().EvalContext().evaluate(path)
        rows[tag] = row
        meta_seeds[tag] = {"n_finite": int(np.isfinite(G).sum()), "fold_meta": fold_meta}
        print(f"=== {tag}: mean {row['stats']['mean_pct']} · r_w {row['stats']['r_w_bp']} · "
              f"n {row['stats']['n']} · maxDD {row['stats']['maxDD']}", flush=True)

    means = [rows[t]["stats"]["mean_pct"] for t in rows]
    rws = [rows[t]["stats"]["r_w_bp"] for t in rows]
    late_rws = [rows[t]["epoch"]["late_2024_2025"]["r_w_bp"] for t in rows]
    mu_m, sd_m = _agg([rows[t]["stats"] for t in rows], None, "mean_pct")
    agg = {
        "n_seeds": len(rows), "mean_mean_pct": mu_m, "mean_std_pct": sd_m,
        "r_w_mean_bp": round(float(np.mean(rws)), 2),
        "r_w_std_bp": round(float(np.std(rws)), 2),
        "r_w24_25_mean_bp": round(float(np.mean([v for v in late_rws if v is not None])), 2),
        "r_w24_25_std_bp": round(float(np.std([v for v in late_rws if v is not None])), 2),
    }
    ctrl = None
    ctrl_ok = False
    try:
        ctrl = n4a().g6e().EvalContext().evaluate(G5T_CHECK_SCORE)
        ctrl_ok = bool(_within(ctrl["stats"]["mean_pct"], EXPECTED_N1_N800["mean"], TOL)
                       and _within(ctrl["stats"]["r_w_bp"], EXPECTED_N1_N800["r_w"], TOL))
    except Exception:  # noqa: BLE001
        ctrl = None
    lb95 = None
    if len(rws) >= 2:
        from scipy import stats as _st
        s_se = float(np.std(rws)) / np.sqrt(len(rws))
        lb95 = agg["r_w_mean_bp"] - _st.t.ppf(0.95, df=len(rws) - 1) * s_se
    beat_all = bool(ctrl and agg["r_w_mean_bp"] > ctrl["stats"]["r_w_bp"]
                    and agg["r_w24_25_mean_bp"] > ctrl["epoch"]["late_2024_2025"]["r_w_bp"])
    beat_ci = bool(ctrl and lb95 is not None and lb95 > ctrl["stats"]["r_w_bp"])

    report = {
        "ticket": "T-20261230-N4", "wave": "N4b", "phase": "set transformer NN",
        "target": a.target, "hp": hp, "seeds": seed_list, "n_folds": n_folds,
        "per_seed": {t: {"mean_pct": rows[t]["stats"]["mean_pct"],
                         "r_w_bp": rows[t]["stats"]["r_w_bp"],
                         "r_w24_25_bp": rows[t]["epoch"]["late_2024_2025"]["r_w_bp"],
                         "n": int(rows[t]["stats"]["n"]),
                         "maxDD": rows[t]["stats"]["maxDD"]} for t in rows},
        "agg": agg, "lb95_rw_bp": (round(lb95, 2) if lb95 is not None else None),
        "gbdt_control": (None if ctrl is None else {
            "mean_pct": ctrl["stats"]["mean_pct"], "r_w_bp": ctrl["stats"]["r_w_bp"],
            "r_w24_25_bp": ctrl["epoch"]["late_2024_2025"]["r_w_bp"],
            "n": int(ctrl["stats"]["n"]), "control_ok": ctrl_ok}),
        "orientir": "NN ≥ GBDT + CI (r_w OOF ∧ 24–25) — иначе «NN снят числом» → N5 с GBDT",
        "beat_gbdt_mean_all": beat_all, "beat_gbdt_ci": beat_ci,
        "runtime": {"total_elapsed_s": round(time.time() - t0_all, 1),
                    "gpu0_after": _nvidia(), "git_sha": _git_sha()},
        "meta_seeds": meta_seeds,
    }
    out_md = ROOT / (REPORT_STEM + ".md")
    out_json = ROOT / (REPORT_STEM + ".json")
    gcp = report["gbdt_control"]
    L = [
        "# N4b — set transformer NN vs GBDT (T-20261230-N4, Ч.2)",
        "",
        f"- Таргет `{a.target}` · HP {hp} · сиды {seed_list} × {n_folds} фолдов. Вход: "
        f"{data['Xseq_meta']['n_slots']} слотов × {data['Xseq_meta']['n_names']} имён × "
        f"T={data['Xseq_meta']['T']} × {data['Xseq_meta']['C']} каналов "
        f"(ret_1h/log_level/range_f/hour/vol_log/valid), PIT as-of close слота, n_test=0.",
        f"- GPU `{report['runtime']['gpu0_after'].get('name')}` · seed {SEED} · всего "
        f"{report['runtime']['total_elapsed_s']} с.",
        "- Контроль (GBDT same-day `trend_ret_8:xgb_md6_lr03_n800`): "
        f"**{'PASS' if ctrl_ok else 'FAIL'}** — mean {gcp['mean_pct'] if gcp else None}, "
        f"r_w {gcp['r_w_bp'] if gcp else None} (N1 0.927/36.41).",
        "",
        "| сид | mean %/мес | r_w бп | r_w 24–25 бп | n | maxDD |",
        "|---|---:|--:|--:|--:|--:|",
    ]
    for t in sorted(rows):
        p = report["per_seed"][t]
        L.append(f"| {t} | {p['mean_pct']} | {p['r_w_bp']} | {p['r_w24_25_bp']} | "
                 f"{p['n']} | {p['maxDD']} |")
    L += ["", "## Агрегат по сидам vs GBDT-контроль", "",
          f"- NN: mean {agg['mean_mean_pct']}±{agg['mean_std_pct']} %/мес · "
          f"r_w {agg['r_w_mean_bp']}±{agg['r_w_std_bp']} бп · r_w24–25 "
          f"{agg['r_w24_25_mean_bp']}±{agg['r_w24_25_std_bp']} бп · "
          f"95% W-LB r_w = {report['lb95_rw_bp']}.",
          f"- GBDT-контроль: mean {gcp['mean_pct'] if gcp else None} · r_w "
          f"{gcp['r_w_bp'] if gcp else None} · r_w24–25 "
          f"{gcp['r_w24_25_bp'] if gcp else None}.",
          f"- **NN ≥ GBDT (mean ALL ∧ 24–25): {beat_all}** · "
          f"**NN ≥ GBDT + CI (95% LB r_w > GBDT r_w): {beat_ci}**.",
          "", "## Вердикт (ориентир N4, план §N4)", "",
          "- NN ≥ GBDT + CI → принят, идём в N5 с NN-скором. Иначе — **«NN снят числом»**: "
          "остаёмся на лучшем GBDT (`trend_ret_8:xgb_md6_lr03_n800`) и идём в N5.",
          "N4 не блокирует книгу; test не читался (n_test=0).", "",
          "## Воспроизведение", "```",
          f".\\scripts\\run.ps1 scripts\\diag\\g8_n4b_train_eval_20261230.py "
          f"--seeds {a.seeds} --epochs {a.epochs} --batch {a.batch} --d-emb {a.d_emb}", "```",
    ]
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str),
                        encoding="utf-8")
    print(json.dumps({"report": REPORT_STEM, "target": a.target, "agg": agg,
                      "gbdt_rw_bp": (gcp["r_w_bp"] if gcp else None),
                      "lb95_rw_bp": report["lb95_rw_bp"], "beat_gbdt_mean_all": beat_all,
                      "beat_gbdt_ci": beat_ci,
                      "elapsed_s": report["runtime"]["total_elapsed_s"]},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
