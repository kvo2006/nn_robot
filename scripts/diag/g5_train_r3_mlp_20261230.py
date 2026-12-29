r"""G5 (PLAN-20261229 rev.4 §5, ADR-0071, T-20261230-G5) — класс R3 MLP.

Парад моделей — класс **R3 MLP** на замороженном dividend-adjusted датасете
``g5-20261230`` (payload ``c0669c94…``): существует ли обученный скор ``G``
(направление=sign(G), конвикшен/сайзинг=|G|), у которого канон-книга judge v5
(``risk_cap_nav=True``) даёт ворота **``r_w ≥ 50 бп ∧ mean > 0``**, устойчиво
OOF, **≥5/7 лет mean>0**?  Ворота зарегистрированы в ``docs/experiments/TRIALS.md``
(T-20261230-G5) ДО прогонов; R1/R2 — честный FAIL (max r_w 43.83 бп).

Протокол (verbatim TRIALS R3):
* purged WFCV-8: fold 0 — warm-up (не обучаем); fold f=1..7 — train на
  ``folds[f].train`` (NaN-таргеты отбрасываются), predict на ``folds[f].eval``.
* Целевой — ``ret_net_h8`` (МНК регрессия на сырые скоры, float32).
* Признаки — PIT: fold-train медиана (impute) + z-score (фичи), статистики
  только по train-фолду (как R1 linear-путь).  Без val-подбора.
* Один конфиг = (hidden, epochs); его OOF-скор = **среднее по 5 сидам**
  (seeds {1,2,3,4,5}) — DSR: 2 hidden × 2 epochs × 5 seeds = **20 триалов**.
* OOF → ``(20087, 153)`` матрица → CS-центрирование по именам в слоте
  (``G[s,c] = pred − nanmean(pred, axis=1)``) → npz key ``G`` → judge-харнесс
  ``g5_judge_20261230.py`` (score=|G|, sides=sign(G), q85-гейт, маска G3,
  shortable 73).

Архитектура (заморожена на все конфиги, фикс. гиперпараметры):
    Linear(51→hidden) → BatchNorm1d → SiLU → Dropout(0.15) → Linear(hidden→1)
    AdamW lr=1e-3, wd=1e-5, batch 16384, фикс. epochs {4,6} (полные проходы),
    CUDA bf16 autocast, детерминированная перетасовка (numpy rng seed·1e5+ep).

Запреты: ``test``/буфер/заповедник НЕ читаются (панель ≤ 2025-04-23 assert);
val не используется при подборе (ничто не подбирается); тихий CPU-обучения
запрещён (require_cuda fail-fast, RULES §6); seed 20261230 фиксирован;
в отчёт — GPU-часы/VRAM/utilization (nvidia-smi + torch.cuda).  Кросс-сессионный
GPU-дрейф NN: числа валидны same-day (canon==RERUN в тот же день).

Запуск (реально, без коммита — коммитит оркестратор):
    .\scripts\run.ps1 scripts\diag\g5_train_r3_mlp_20261230.py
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

from g5_train_r1r2_20261230 import (          # noqa: E402  (переиспользование канона)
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

HIDDENS = (128, 256)
EPOCHS = (4, 6)
SEEDS = (1, 2, 3, 4, 5)

LR = 1e-3
WD = 1e-5
BATCH = 16384
DROPOUT = 0.15
N_EST = None                       # не используется (фикс. epochs)

TARGET_MAIN = "ret_net_h8"
TARGET_REF = "rank_pct_h8"


def _configs() -> list[dict]:
    out = []
    for h in HIDDENS:
        for e in EPOCHS:
            out.append(dict(cls="R3", model="mlp", hidden=int(h), epochs=int(e),
                            tag=f"mlp_h{h}_e{e}"))
    return out


class MLPReg(nn.Module):
    """Single-hidden MLP: Linear→BatchNorm→SiLU→Dropout→Linear(→1)."""

    def __init__(self, n_feat: int, hidden: int, dropout: float = DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(n_feat), int(hidden)),
            nn.BatchNorm1d(int(hidden)),
            nn.SiLU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(hidden), 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# preprocess: fold-train PIT (медиана-impute + z-score), кэш на фолд
# ---------------------------------------------------------------------------

def preprocess_folds(data: dict) -> dict:
    """Per-fold фичи/таргеты (float32) — статистики только по train-фолду (PIT).

    Кэшируется один раз (не зависит от hidden/epochs/seed): Xtr/ytr/Xev на фолд.
    """
    X, Y = data["X"], data["Y"]
    folds = data["folds"]
    i_main = data["i_main"]
    prep: dict = {}
    for f in range(1, 8):
        tr_raw = folds[f]["train"]
        y_tr = np.asarray(Y[tr_raw, i_main], dtype=np.float64)
        keep = np.isfinite(y_tr)
        tr = tr_raw[keep]
        st = fold_stats(X[tr])
        Xtr = impute_std(X[tr], st)                        # float32
        ytr = np.asarray(y_tr[keep], dtype=np.float32)
        ev = folds[f]["eval"]
        Xev = impute_std(X[ev], st)                        # float32
        prep[f] = dict(Xtr=Xtr, ytr=ytr, Xev=Xev, ev=ev,
                       n_train=int(keep.sum()), n_eval=int(len(ev)),
                       n_drop_nan_target=int(len(tr_raw) - int(keep.sum())))
    return prep


# ---------------------------------------------------------------------------
# один фолд: train MLP (fixed epochs) -> predict eval (bf16 CUDA)
# ---------------------------------------------------------------------------

def train_mlp_fold(Xtr: np.ndarray, ytr: np.ndarray, Xev: np.ndarray,
                   hidden: int, epochs: int, seed: int, device: str,
                   batch: int = BATCH) -> np.ndarray:
    """Один фолд MLP на CUDA bf16.  Возвращает pred на Xev (float64)."""
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    n_feat = Xtr.shape[1]
    net = MLPReg(n_feat, hidden, DROPOUT).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.MSELoss()

    Xg = torch.as_tensor(np.ascontiguousarray(Xtr), dtype=torch.float32,
                         device=device)
    yg = torch.as_tensor(np.ascontiguousarray(ytr), dtype=torch.float32,
                         device=device)
    n = Xg.shape[0]

    for ep in range(int(epochs)):
        rng = np.random.default_rng(int(seed) * 100_000 + int(ep))
        perm = rng.permutation(n)
        net.train()
        for s in range(0, n, int(batch)):
            idx = perm[s:s + int(batch)]
            xb, yb = Xg[idx], yg[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()

    net.eval()
    pred = np.empty(len(Xev), dtype=np.float64)
    Xeg = torch.as_tensor(np.ascontiguousarray(Xev), dtype=torch.float32,
                          device=device)
    with torch.no_grad(), torch.autocast(device_type="cuda",
                                         dtype=torch.bfloat16):
        for s in range(0, len(Xev), int(batch)):
            pred[s:s + int(batch)] = net(Xeg[s:s + int(batch)]).float().cpu().numpy()
    return pred


# ---------------------------------------------------------------------------
# runner конфига (hidden, epochs): 5 сидов -> OOF-mean
# ---------------------------------------------------------------------------

def run_config(cfg: dict, data: dict, prep: dict, device: str,
               seeds: tuple = SEEDS) -> dict:
    n_obs = int(data["n_obs"])
    seeds = list(seeds)
    oof_per_seed: dict[int, np.ndarray] = {}
    fold_meta: dict[int, dict] = {}
    t0 = time.time()
    for sd in seeds:
        oof = np.full(n_obs, np.nan, dtype=np.float64)
        for f in range(1, 8):
            p = prep[f]
            pred = train_mlp_fold(p["Xtr"], p["ytr"], p["Xev"],
                                  cfg["hidden"], cfg["epochs"], sd, device)
            oof[p["ev"]] = pred
        oof_per_seed[sd] = oof
        torch.cuda.empty_cache()
    for f in range(1, 8):
        p = prep[f]
        fold_meta[f] = {"n_train": p["n_train"], "n_eval": p["n_eval"],
                        "n_drop_nan_target": p["n_drop_nan_target"]}
    # OOF = среднее по сидам (одинаковый финитный паттерн у всех сидов)
    stack = np.stack([oof_per_seed[sd] for sd in seeds], axis=0)     # (5, n_obs)
    oof_mean = np.nanmean(stack, axis=0)
    meta = {"folds": fold_meta, "seeds": seeds,
            "elapsed_s": round(time.time() - t0, 2)}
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
        "# G5 — R3 MLP парад (T-20261230-G5): канон-книга на dividend-adjusted",
        "",
        f"- Дадасет `g5-20261230` payload `{data['payload_sha256'][:12]}…` · "
        f"{data['n_obs']} obs × {data['n_features']} фич, макс-день {maxday} "
        f"(assert ≤ 2025-04-23) · n_test=0.",
        f"- Целевой `{TARGET_MAIN}` (МНК-регрессия, сырые скоры); "
        f"конфиг = (hidden, epochs), OOF = среднее 5 сидов; DSR-20.",
        f"- Архитектура: Linear→BN→SiLU→Dropout({DROPOUT})→1 · AdamW "
        f"lr={LR} wd={WD} · batch {BATCH} · CUDA bf16 · фикс. epochs.",
        f"- Ворота: **r_w ≥ 50 бп ∧ mean > 0 ∧ ≥5/7 лет** (TRIALS T-20261230-G5). "
        f"Вердикт по R3: **{'PASS' if vd['pass'] else 'FAIL'}** "
        f"(best `{vd['best_config']}`).",
        f"- Runtime: GPU `{runtime.get('gpu_name')}` · seed {SEED} · "
        f"всего {runtime.get('total_elapsed_s')} с · VRAM peak "
        f"{runtime.get('peak_mb')} МБ · util {runtime.get('util_pct')} %.",
        "",
        "| конфиг | hidden | epochs | mean %/мес | r_w бп | T | c бп | Ω % | maxDD | n | "
        "EV бп | r_w≥50∧mean>0 | ≥5/7 лет | по-годовая mean |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|:-:|:-:|---|",
    ]
    for tag in sorted(rows):
        r = rows[tag]
        st = r["book_adj"]
        g = r["_gate"]
        L.append(
            f"| {tag} | {r['_cfg']['hidden']} | {r['_cfg']['epochs']} | "
            f"{st['mean_pct']} | {st['r_w_bp']} | "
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
    L += ["", "## Вердикт",
          "- **PASS (R3: кандидат есть → G6)**" if vd["pass"]
          else "- **FAIL (R3: кандидата нет; следующий класс R4 seq — запускает оркестратор)**",
          f"- `{json.dumps(vd, ensure_ascii=False)}`",
          "",
          "## Воспроизведение",
          "```",
          ".\\scripts\\run.ps1 scripts\\diag\\g5_train_r3_mlp_20261230.py",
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
        "ticket": "T-20261230-G5", "wave": "G5", "classes": ["R3"],
        "dataset_payload": data["payload_sha256"], "seed": SEED,
        "seeds": list(SEEDS),
        "configs": rows, "verdict": vd, "runtime": runtime,
        "reproduce": ".\\scripts\\run.ps1 scripts\\diag\\g5_train_r3_mlp_20261230.py",
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out_json


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="reports/g5-r3-mlp-20261230",
                    help="префикс {out}.json/.md; S.npz — в {out}-scores/")
    ap.add_argument("--configs", default="",
                    help="подмножество тэгов через запятую (по умолчанию — все 4)")
    ap.add_argument("--seeds", default="",
                    help="подмножество сидов через запятую (smoke; по умолчанию — все 5)")
    ap.add_argument("--no-judge", action="store_true",
                    help="train+score только, без судьи (smoke пайплайна)")
    a = ap.parse_args(argv)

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

    t0 = time.time()
    rows: dict[str, dict] = {}
    runtime = {"meta": {"gpu0_before": gpu0}}
    max_peak_mb = 0.0

    # кэш признаков per-fold (PIT) — не зависит от конфига/сида
    prep = preprocess_folds(data)

    gj = None
    if not a.no_judge:
        gj = _load_judge()
        _ = gj.provider()                      # прогрев (тяжёлый, один раз)

    for cfg in cfgs:
        tag = cfg["tag"]
        print(f"=== G5 R3 {tag} (hidden {cfg['hidden']}, epochs {cfg['epochs']}) ...",
              flush=True)
        t_c = time.time()
        res = run_config(cfg, data, prep, device, seeds=seeds)
        S_main = cs_center(build_g_matrix(res["oof"], slot_row, name_col))
        peak_mb = round(float(torch.cuda.max_memory_allocated()) / 1e6, 1) \
            if torch.cuda.is_available() else 0.0
        max_peak_mb = max(max_peak_mb, peak_mb)

        score_dir = ROOT / (a.out_dir + "-scores")
        score_dir.mkdir(parents=True, exist_ok=True)
        score_path = score_dir / f"{tag}.S.npz"
        prov = {"ticket": "T-20261230-G5", "class": "R3", "model": "mlp",
                "config": cfg, "target": TARGET_MAIN, "seed": SEED,
                "training_seeds": list(SEEDS),
                "cs_center": "G[s,c]=pred−nanmean(pred,row)", "oof_folds": "1..7 (fold0 skip)",
                "agg": "mean of 5 seeds",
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

        # справка: корреляция OOF с главным таргетом (OOF R)
        fin = np.isfinite(res["oof"])
        if int(fin.sum()) > 10:
            ym = np.asarray(data["Y"][:, data["i_main"]], dtype=np.float64)
            of = res["oof"][fin]
            yf = ym[fin]
            keepy = np.isfinite(yf)
            # OOF R² по фолдам с финитным таргетом (диагностика)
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
            # seed-спред (in-memory судья, без файлов)
            o["seed_spread"] = _seed_spread(res["oof_per_seed"], gj,
                                            slot_row, name_col)
            rows[tag] = o
        rec["judge_elapsed_s"] = round(time.time() - t_c, 1)
        runtime["meta"][tag] = rec
        print(f"... {tag}: judge {rec['judge_elapsed_s']} с", flush=True)

    if not rows:
        print("!! no_judge: судья не запускался")
        return 0

    runtime["gpu0_after"] = nvidia_smi()
    runtime["total_elapsed_s"] = round(time.time() - t0, 1)
    runtime["peak_mb"] = round(max_peak_mb, 1)
    runtime["gpu_name"] = gpu0.get("name")
    runtime["util_pct"] = gpu0.get("util_pct")
    runtime["git_sha"] = git_sha()

    out_json = ROOT / (a.out_dir + ".json")
    write_reports(rows, data, runtime, out_json)
    vd = verdict(rows)
    print(json.dumps({"verdict": vd, "report": str(out_json),
                      "elapsed_s": runtime["total_elapsed_s"],
                      "peak_mb": runtime["peak_mb"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
