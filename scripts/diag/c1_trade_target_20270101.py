r"""C1 (PLAN-20270101 «FULL-STACK», ADR-0096 → C1) — таргет = сделка, а не возврат.

Пре-рег: T-20270101-C1 (docs/experiments/TRIALS.md), обновлён по red-team
(K1 raw-паритет / K2 dstop-исключение / K3 held=абс.слоты / V1 gap-fill
в метке / V2 AU = фактический ts выхода, по-имени / V3 гейт с годовой
устойчивостью / V4 env-pin перед replay).

Цель C1 (диагностика, не кандидат, n_test=0): на том же X90 (D1: канон-51 +
g6-1m-36 + спред-3, бит-в-бит) и том же frozen GBDT-rank `xgb_md6_lr03_n800`
заменить возвратный таргет G1/D1/D2 (per-slot ранг forward net-return) на
**таргет-сделку** — per-slot ``rank_pct_h24`` ожидаемого R-multiple под
фактической геометрией судьи v6 (``SL=max(0.02, 2·ATR_own)``, ``TP=4·SL``,
H=24 own-бара, wall_cap=48, вход delay-7′). Плюс веса уникальности (AU,
по-имени). Модель оптимизирует ровно то, что судит судья (исход сделки), —
гейт — ΔEV-книга v6 (рука c1 с AU) vs G1: improves + годовая устойчивость.

Геометрия метки — зеркало судьи v6 бит-в-бит (`c1_labels_20270101.py`,
проверяется паритетом против `res.trade_geo` книги G1: class/held/raw_ret
100 % на не-dstop сделках; kill-условие при skew).

Инварианты: панель B1 ≤ 2025-12-02; фолды build_cv (purge/embargo 8/24,
ADR-0090); оценки dividend-adjusted; `test` не читается (n_test=0, assert);
ворота/риск-лимиты не меняются; судья v6 — политика канона (b2 CFG
k=4/H=24/dec .65/floor −2%/guards). GPU обязателен (device=cuda, require_cuda
fail-fast, RULES §6). 2 руки (c1 — AU, c1nw — без) × 5 сидов + replay D1 seed0.

Запуск:
    .\scripts\run.ps1 scripts\diag\c1_trade_target_20270101.py            (полный)
    .\scripts\run.ps1 scripts\diag\c1_trade_target_20270101.py --only-data (CPU: данные+паритет, без GPU)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b1_lake_panel_20270101 as b1                  # noqa: E402
import b2_book_20270101 as b2book                    # noqa: E402  (build_p_ctx(), book(), by_year())
import b2_feature_groups_20270101 as b2fg            # noqa: E402  (ensure_panel/build_cv/ic_vector/flatten)
import c1_labels_20270101 as c1l                     # noqa: E402  (build_trade_labels, label_summary)
import g5_dataset_20261230 as g5d                    # noqa: E402
import g5_target_train_20261230 as g5t               # noqa: E402  (score_axis reference, cs_center, axis_target)
from nn_robot.data import hg_d2_features as d2f      # noqa: E402  (_slot_pct_rank)
from nn_robot.data.weights import average_uniqueness  # noqa: E402  (AU)

SEED = 20270101
TICKET = "T-20270101-C1"
CACHE = ROOT / ".tmp" / "c1-20270101"
D1_CACHE = ROOT / ".tmp" / "d1-20270101"
B2_CACHE = ROOT / ".tmp" / "b2-20270101"
REPORT_STEM = ROOT / "reports" / "c1-trade-target-20270101"
H = 24
WARMUP = b2fg.WARMUP_SLOTS            # 60
CFG = dict(b2fg.CFG)                  # frozen xgb_md6_lr03_n800

AXIS_C1 = dict(name="rank_trade_r_mult", target="rank_trade_r_mult", kind="rank")
AXIS_RET = dict(name="rank_pct_h24", target="rank_pct_h24", kind="rank")

XGB_EARLY_STOP = g5t.XGB_EARLY_STOP
XGB_EVAL_METRIC = g5t.XGB_EVAL_METRIC


def git_rev() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. метка-сделка -> таргет-ранг + AU-веса (CPU, кэшируется)
# ---------------------------------------------------------------------------

def build_targets_weights(panel, df, sh_adj) -> dict:
    """Таргет C1 (rank_pct_h24 r_mult_long) и AU-веса (по-имени) на строках df."""
    n_slots, n_names = int(panel.n), int(panel.m)
    labels = c1l.build_trade_labels(panel, sh_adj["ep"], sh_adj["atr"])
    R = labels["r_mult_long"]
    tgt = d2f._slot_pct_rank(R)                       # (n,m) per-slot rank [0,1]
    slot_row = df["slot_row"].to_numpy(dtype=np.int64)
    name_col = df["name_col"].to_numpy(dtype=np.int64)
    Y = b2fg.flatten(tgt, slot_row, name_col).reshape(-1, 1).astype(np.float32)

    # AU по-имени: конкуренция только между окнами той же колонки (red-team V2).
    hidx = np.asarray(sh_adj["hidx_dt"], dtype="datetime64[ns]")
    t1_mat = labels["t1_slot_long"]
    au_mat = np.full((n_slots, n_names), np.nan, dtype=np.float64)
    for j in range(n_names):
        fin = np.isfinite(R[:, j])
        if not fin.any():
            continue
        slots = np.flatnonzero(fin)
        t0 = hidx[slots]
        t1s = np.clip(t1_mat[slots, j].astype(np.int64), 0, n_slots - 1)
        t1 = hidx[t1s]
        dfw = pd.DataFrame({"t0": pd.DatetimeIndex(t0), "t1": pd.DatetimeIndex(t1)})
        au_mat[slots, j] = average_uniqueness(dfw)
    W = b2fg.flatten(au_mat, slot_row, name_col)

    diag = c1l.label_summary(labels, side="long")
    diag["n_au_fin"] = int(np.isfinite(W).sum())
    diag["sum_au"] = round(float(np.nansum(W)), 1)
    diag["au_q"] = [round(float(v), 4) for v in
                    np.nanpercentile(W, [5, 25, 50, 75, 95])]
    diag["n_y_trade"] = int(np.isfinite(Y).sum())
    return dict(labels=labels, Y=Y, W=W, diag=diag, tgt=tgt)


# ---------------------------------------------------------------------------
# 2. паритет метки vs книга G1 (обязательный sanity; kill-условие)
# ---------------------------------------------------------------------------

def parity_book(panel, sh_adj, judge, G1_G) -> dict:
    """Сверить labeler против res.trade_geo книги G1 (не-dstop 100 %)."""
    secids = [str(s) for s in panel.secids]
    secid2idx = {s: i for i, s in enumerate(secids)}
    labels = c1l.build_trade_labels(panel, sh_adj["ep"], sh_adj["atr"])
    p_ctx = b2book.build_p_ctx()
    st_g1, res_g1, _ = b2book.book(p_ctx, judge, G1_G, k=int(b2book.CFG["k"]),
                                   H=int(b2book.CFG["H"]), guards=True,
                                   dec=float(b2book.CFG["dec"]))
    tg = res_g1.trade_geo
    cls_map = {"sl": 0.0, "tp": 1.0, "time": 2.0}
    n_dstop, n_par, n_tail, n_mm = 0, 0, 0, 0
    max_raw_diff = 0.0
    mismatches: list[dict] = []
    for t in tg:
        why = str(t["why"])
        if why == "dstop":
            n_dstop += 1
            continue
        sd = int(t["sd"])
        col = secid2idx.get(str(t["secid"]))
        s0 = int(t["s0"])
        if col is None:
            n_mm += 1
            mismatches.append(dict(kind="no_col", secid=str(t["secid"])))
            continue
        if sd == 1:
            cls_l = labels["cls_long"][s0, col]
            raw_l = labels["raw_ret_long"][s0, col]
            held_l = labels["held_long"][s0, col]
        else:
            cls_l = labels["cls_short"][s0, col]
            raw_l = labels["raw_ret_short"][s0, col]
            held_l = labels["held_short"][s0, col]
        if not (np.isfinite(cls_l) and np.isfinite(raw_l) and np.isfinite(held_l)):
            n_tail += 1
            mismatches.append(dict(kind="tail", secid=str(t["secid"]), s0=s0, sd=sd,
                                   why=why))
            continue
        n_par += 1
        cls_ok = bool(abs(float(cls_l) - cls_map[why]) < 1e-9)
        held_ok = bool(int(held_l) == int(t["held"]))
        raw_diff = abs(float(raw_l) - float(t["r"]))
        max_raw_diff = max(max_raw_diff, raw_diff)
        if not (cls_ok and held_ok and raw_diff <= 1e-6):
            n_mm += 1
            mismatches.append(dict(kind="mismatch", secid=str(t["secid"]), s0=s0,
                                   sd=sd, why=why, cls_l=float(cls_l),
                                   held_l=float(held_l), held_judge=int(t["held"]),
                                   raw_l=float(raw_l), r=float(t["r"]),
                                   raw_diff=round(raw_diff, 12)))
    out = dict(n_dstop=n_dstop, n_parity=int(n_par), n_tail=int(n_tail),
               n_mismatch=int(n_mm), max_raw_diff=round(max_raw_diff, 12),
               book_mean_pct=st_g1["mean_pct"], book_n=int(st_g1["n"]),
               mismatches=mismatches[:20])
    out["ok"] = bool((n_mm == 0) and (n_tail == 0) and (n_par > 0)
                     and (max_raw_diff <= 1e-6))
    return out


# ---------------------------------------------------------------------------
# 3. score_axis_c1 = копия g5t.score_axis + sample_weight W (W=None — бит-в-бит)
# ---------------------------------------------------------------------------

def _xgb_base_params_c1(cfg: dict, objective: str, metric: str) -> dict:
    p = dict(
        max_depth=int(cfg["max_depth"]), learning_rate=float(cfg["eta"]),
        min_child_weight=float(cfg["min_child_weight"]),
        n_estimators=int(cfg["n_estimators"]),
        subsample=float(cfg["subsample"]),
        colsample_bytree=float(cfg.get("colsample_bytree", 1.0)),
        reg_lambda=1.0, reg_alpha=0.0,
        objective=objective, eval_metric=metric,
        tree_method="hist", device="cuda",
        random_state=int(g5t.SEED), verbosity=0,
    )
    return p


def run_xgb_rank_c1(Xfit, yfit, gfit, Xstop, ystop, gstop, Xev, gev, cfg,
                    w_group: np.ndarray | None) -> tuple[np.ndarray, int]:
    """rank:pairwise (query=slot) c query-group весом; w_group=None — бит-в-бит run_xgb_rank.

    xgboost rank:pairwise принимает ``sample_weight`` длины «число query-групп»
    (не per-sample) — см. пре-рег T-20270101-C1 (ограничение проверено на старте).
    """
    from xgboost import XGBRanker
    p = _xgb_base_params_c1(cfg, "rank:pairwise", "ndcg@10")
    p["early_stopping_rounds"] = XGB_EARLY_STOP if len(Xstop) >= 50 else None
    yi = np.clip(np.rint(np.asarray(yfit, dtype=np.float64) * 30.0),
                 0.0, 30.0).astype(np.int64)
    ys = np.clip(np.rint(np.asarray(ystop, dtype=np.float64) * 30.0),
                 0.0, 30.0).astype(np.int64)
    m = XGBRanker(**p)
    kw: dict = {}
    if w_group is not None:
        assert len(w_group) == len(gfit), "group-вес != число групп (len(gfit))"
        kw["sample_weight"] = np.asarray(w_group, dtype=np.float64)
    m.fit(Xfit, yi, group=gfit,
          eval_set=None if p["early_stopping_rounds"] is None else [(Xstop, ys)],
          eval_group=None if p["early_stopping_rounds"] is None else [gstop],
          verbose=False, **kw)
    n_best = int(m.best_iteration) + 1 if m.best_iteration is not None \
        else int(cfg["n_estimators"])
    pred = m.predict(Xev)
    return np.asarray(pred, dtype=np.float64), n_best


def score_axis_c1(data: dict, cfg: dict, axis: dict, device: str,
                  w_arr: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """OOF одной (axis, cfg) + sample_weight; w_arr=None == g5t.score_axis."""
    X, Y = data["X"], data["Y"]
    folds = data["folds"]
    oof = np.full(data["n_obs"], np.nan, dtype=np.float64)
    meta: dict = {"folds": {}, "n_best": {}}
    t0 = time.time()
    is_rank = axis["kind"] == "rank"
    is_bin = axis["kind"] == "binary"
    is_mc = axis["kind"] == "multiclass"

    for f in range(1, 8):
        tr = folds[f]["train"]
        ev = folds[f]["eval"]
        ytr = g5t.axis_target(data, axis, tr)
        yev = g5t.axis_target(data, axis, ev)
        keep = np.isfinite(ytr)
        tr_ok = tr[keep]
        ytr_ok = ytr[keep]
        st = g5t.fold_stats(X[tr_ok])
        ev_all = ev

        if cfg["cls"] == "R1":
            # линейная нога — не используется в C1 (R2), сохранена для верности копии.
            from g5_target_train_20261230 import linear_fit_predict  # noqa: PLC0415
            Xtr = g5t.impute_std(X[tr_ok], st)
            Xev = g5t.impute_std(X[ev_all], st)
            if is_mc:
                y_tp = np.where(ytr_ok == 1.0, 1.0,
                                np.where(ytr_ok == 0.0, 0.0, np.nan))
                y_sl = 1.0 - y_tp
                pr_sl = linear_fit_predict(Xtr, y_sl, Xev, cfg, device)
                pr_tp = linear_fit_predict(Xtr, y_tp, Xev, cfg, device)
                pred = pr_tp - pr_sl
            else:
                pred = linear_fit_predict(Xtr, ytr_ok, Xev, cfg, device)
            oof[ev_all] = pred
            meta["folds"][f] = {"n_train": int(len(tr_ok)), "n_eval": int(len(ev_all))}
        else:
            Xtr = g5t.impute(X[tr_ok], st)
            fit_id = np.flatnonzero(np.isin(tr_ok, folds[f]["fit"]))
            stop_id = np.flatnonzero(np.isin(tr_ok, folds[f]["stop"]))
            Xfit, Xstop = Xtr[fit_id], Xtr[stop_id]
            yfit = ytr_ok[fit_id]
            ystop = ytr_ok[stop_id]
            ok_fit = np.isfinite(yfit)
            ok_stop = np.isfinite(ystop)
            Xfit, yfit = Xfit[ok_fit], yfit[ok_fit]
            Xstop, ystop = Xstop[ok_stop], ystop[ok_stop]
            Xev = g5t.impute(X[ev_all], st)
            n_drop = int((~ok_fit).sum()) + int((~ok_stop).sum())

            w_fit = None
            w_group = None
            if w_arr is not None:
                # per-sample веса (== len(yfit); support == y support)
                w_smp = w_arr[tr_ok][fit_id][ok_fit]
                assert not np.isnan(w_smp).any(), "W NaN на фит-строках"
                if is_rank:
                    # xgboost: rank:pairwise принимает sample_weight ЛИШЬ длиной
                    # «число query-групп» (проверено на старте) => вес слота =
                    # mean(AU сэмплов слота с целевой меткой).
                    rows_g = tr_ok[fit_id][ok_fit]
                    sq = data["slot_row"]
                    _, inv_g = np.unique(sq[rows_g], return_inverse=True)
                    cnt = np.bincount(inv_g)
                    w_group = (np.bincount(inv_g, weights=np.asarray(w_smp, dtype=np.float64))
                               / np.maximum(cnt, 1))
                else:
                    w_fit = np.asarray(w_smp, dtype=np.float64)

            if is_rank:
                sq = data["slot_row"]

                def _groups(rows):
                    _, inv = np.unique(sq[rows], return_inverse=True)
                    return np.bincount(inv).astype(np.int64)

                g_fit = _groups(tr_ok[fit_id][ok_fit])
                g_stop = _groups(tr_ok[stop_id][ok_stop])
                gev = _groups(ev_all)
                assert w_group is None or len(w_group) == len(g_fit), \
                    "per-group вес != число групп fit"
                pred, n_best = run_xgb_rank_c1(Xfit, yfit, g_fit, Xstop, ystop, g_stop,
                                               Xev, gev, cfg, w_group)
            elif is_bin:
                from g5_target_train_20261230 import run_xgb_binary  # noqa: PLC0415
                pred, n_best = run_xgb_binary(
                    Xfit, (yfit > 0.5).astype(np.float64),
                    Xstop, (ystop > 0.5).astype(np.float64), Xev, cfg)
            elif is_mc:
                from g5_target_train_20261230 import run_xgb_multiclass  # noqa: PLC0415
                pred, n_best = run_xgb_multiclass(
                    Xfit, yfit.astype(np.int64),
                    Xstop, ystop.astype(np.int64), Xev, cfg,
                    lambda ptp, psl: (ptp - psl))
            else:
                from g5_target_train_20261230 import run_xgb_regress  # noqa: PLC0415
                pred, n_best = run_xgb_regress(Xfit, yfit, Xstop, ystop, Xev, cfg)
            oof[ev_all] = pred
            meta["folds"][f] = {"n_fit": int(len(fit_id)), "n_stop": int(len(stop_id)),
                                "n_eval": int(len(ev_all)), "n_best": n_best,
                                "n_drop_nan_target": n_drop}
            meta["n_best"][f] = n_best
    meta["elapsed_s"] = round(time.time() - t0, 2)
    return oof, meta


# ---------------------------------------------------------------------------
# 4. main ---------------------------------------------------------------------
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only-data", action="store_true",
                    help="CPU: данные (метка+таргет+AU) + паритет; без GPU")
    ap.add_argument("--seeds", type=int, default=5, help="число сидов на руку")
    ap.add_argument("--seed-start", type=int, default=SEED, help="первый seed")
    a = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------------- данные (CPU) -------------------------------------------
    from nn_robot.signal.surge_judge_v6 import judge_hh_v6 as judge  # noqa: E402
    pr = b2fg.ensure_panel()
    panel = pr["panel_adj"]
    n_slots, n_names = int(panel.n), int(panel.m)
    df, slot_arr, col_arr, data_folds = b2fg.build_cv(panel)
    n_obs = int(len(df))
    slot_row = df["slot_row"].to_numpy(dtype=np.int64)
    assert pd.Timestamp(df["day"].max()) <= b1.VAL_END_B1, "index после val_end (test!)"
    p_ctx = b2book.build_p_ctx()
    sh_adj = p_ctx["sh_adj"]

    x_path = D1_CACHE / "x90.f32.npy"
    assert x_path.exists(), "X90 D1 отсутствует — сначала d1_gbdt_rank"
    x90_sha = sha256_file(x_path)
    X = np.asarray(np.load(x_path, mmap_mode="r"), dtype=np.float32)
    print(f"[c1-data] panel {n_slots}×{n_names} · n_obs {n_obs} · X90 "
          f"{X.shape[1]} feat sha {x90_sha[:12]}", flush=True)

    tw = build_targets_weights(panel, df, sh_adj)
    Y_c1 = tw["Y"]
    W = tw["W"]
    print(f"[c1-target] Y_trade fin {int(np.isfinite(Y_c1).sum())}/{n_obs} · "
          f"AU fin {int(np.isfinite(W).sum())} sum {tw['diag']['sum_au']} · "
          f"label {json.dumps({k: tw['diag'][k] for k in ('n_sl', 'n_tp', 'n_time', 'p_tp_cond', 'time_fract', 'mean_r')}, ensure_ascii=False)}",
          flush=True)
    np.save(CACHE / "y_trade.f32.npy", Y_c1.astype(np.float32))
    np.save(CACHE / "w_au.f32.npy", W.astype(np.float32))
    np.savez(CACHE / "labels.npz",
             cls_long=tw["labels"]["cls_long"],
             raw_ret_long=tw["labels"]["raw_ret_long"],
             r_mult_long=tw["labels"]["r_mult_long"])

    # ---------------- паритет (CPU; kill) ------------------------------------
    import xgboost as xgb  # noqa: E402  (env-pin V4)
    G1_G = np.asarray(np.load(B2_CACHE / "g_G1.npz")["G"], dtype=np.float64)
    par = parity_book(panel, sh_adj, judge, G1_G)
    print(f"[c1-parity] {json.dumps({k: par[k] for k in ('n_parity', 'n_dstop', 'n_tail', 'n_mismatch', 'max_raw_diff', 'ok')}, ensure_ascii=False)}",
          flush=True)
    if not par["ok"]:
        print("PARITY FAIL: train/serve skew — BLOCKED (см. mismatches)", flush=True)
        for mm in par["mismatches"]:
            print("   ", mm, flush=True)
        return 3

    xgboost_version = xgb.__version__
    print(f"[c1-env] xgboost {xgboost_version} (lock-pin V4)", flush=True)

    if a.only_data:
        out = dict(mode="only-data", x90_sha256=x90_sha,
                   n_obs=n_obs, n_slots=n_slots, n_names=n_names,
                   label=tw["diag"], parity=par, xgboost_version=xgboost_version,
                   n_test_read=0, elapsed_s=round(time.time() - t0, 1))
        (CACHE / "data_diag.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0

    # ---------------- GPU ----------------------------------------------------
    import torch  # noqa: E402
    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")
    device = "cuda:0"
    b2fg.set_determinism()
    gpu0 = g5t.nvidia_smi() if hasattr(g5t, "nvidia_smi") else {}
    print(f"[c1-train] CFG={CFG['tag']} axis={AXIS_C1['name']} n_seeds={a.seeds} "
          f"gpu={gpu0.get('name', '?')}", flush=True)

    def _run(data: dict, axis: dict, w_arr: np.ndarray | None, tag: str,
             out_prefix: str) -> tuple[np.ndarray, list, dict]:
        oofs: list[np.ndarray] = []
        meta_last: dict | None = None
        for i in range(a.seeds):
            g5t.SEED = a.seed_start + i
            oof, meta = score_axis_c1(data, CFG, axis, device, w_arr)
            oofs.append(np.asarray(oof, dtype=np.float64))
            meta_last = meta
            np.save(CACHE / f"{out_prefix}_oof_seed{i}.f32.npy", oof.astype(np.float32))
            torch.cuda.empty_cache()
            print(f"[{tag} seed {a.seed_start+i}] n_best={meta['n_best']} "
                  f"time={meta['elapsed_s']}s", flush=True)
        mean_oof = np.mean(oofs, axis=0)
        G = g5t.cs_center(b2fg.build_g_matrix_b1(mean_oof, slot_row, col_arr,
                                                 n_slots, n_names))
        np.savez(CACHE / f"g_{out_prefix}.npz", G=G)
        return G, oofs, (meta_last or {})

    # replay D1 seed0 (таргет-возврат, W=None) — валидация конвейера ≤1e-6
    Y_ret = np.asarray(np.load(D1_CACHE / "y_rank.f32.npy", mmap_mode="r"),
                       dtype=np.float32)
    data_replay = {"X": X, "Y": Y_ret, "n_obs": n_obs, "folds": data_folds,
                   "slot_row": slot_row, "target_names": [AXIS_RET["target"]]}
    g5t.SEED = a.seed_start
    oof_r, meta_r = score_axis_c1(data_replay, CFG, AXIS_RET, device, None)
    G_replay = g5t.cs_center(b2fg.build_g_matrix_b1(oof_r, slot_row, col_arr,
                                                    n_slots, n_names))
    G_d1_seed0 = np.asarray(np.load(D1_CACHE / "g_seed0.npz")["G"], dtype=np.float64)
    replay_max = float(np.nanmax(np.abs(G_replay - G_d1_seed0)))
    print(f"[c1-replay] D1 seed0 max|ΔG| = {replay_max:.3e} (треб ≤1e-6)", flush=True)
    if replay_max > 1e-6:
        print("REPLAY FAIL: конвейер не бит-в-бит D1 — BLOCKED (V4)",
              flush=True)
        return 4

    data_c1 = {"X": X, "Y": Y_c1, "n_obs": n_obs, "folds": data_folds,
               "slot_row": slot_row, "target_names": [AXIS_C1["target"]]}
    G_c1, oofs_c1, meta_c1 = _run(data_c1, AXIS_C1, W, "c1", "c1")
    G_c1nw, oofs_c1nw, meta_c1nw = _run(data_c1, AXIS_C1, None, "c1nw", "c1nw")

    # ---------------- книга судьи v6 ------------------------------------------
    st_c1, res_c1, _ = b2book.book(p_ctx, judge, G_c1, k=4, H=H, guards=True, dec=0.65)
    st_c1nw, res_c1nw, _ = b2book.book(p_ctx, judge, G_c1nw, k=4, H=H, guards=True, dec=0.65)
    st_g1, res_g1, _ = b2book.book(p_ctx, judge, G1_G, k=4, H=H, guards=True, dec=0.65)
    assert st_c1["n_test"] == 0 and st_c1nw["n_test"] == 0 and st_g1["n_test"] == 0
    by_g1 = b2book.by_year(res_g1, sh_adj)
    by_c1 = b2book.by_year(res_c1, sh_adj)
    by_c1nw = b2book.by_year(res_c1nw, sh_adj)
    print(f"[c1-book] G1 {st_g1['mean_pct']} %/мес r_w {st_g1['r_w_bp']} (ожид .643/30.83) · "
          f"c1 {st_c1['mean_pct']} · c1nw {st_c1nw['mean_pct']}", flush=True)

    # ворота 1: c1 (AU) vs G1 — improves + годовая устойчивость
    d_mean = float(st_c1["mean_pct"] - st_g1["mean_pct"])
    d_rw = float(st_c1["r_w_bp"] - st_g1["r_w_bp"])
    years = sorted(int(y) for y in (set(by_g1) & set(by_c1)) if str(y).isdigit())
    ys = [(int(y), float(by_c1[str(y)]["mean_pct"]), float(by_g1[str(y)]["mean_pct"]))
          for y in years
          if by_c1.get(str(y), {}).get("mean_pct") is not None
          and by_g1.get(str(y), {}).get("mean_pct") is not None]
    n_pos_years = int(sum(1 for _, m_c1, m_g1 in ys if m_c1 > m_g1))
    dy = np.array([m_c1 - m_g1 for _, m_c1, m_g1 in ys], dtype=float)
    if len(dy) >= 2:
        se = float(np.std(dy, ddof=1) / np.sqrt(len(dy)))
        t_yr = float(np.mean(dy) / se) if se > 0 else np.nan
    else:
        t_yr = np.nan
    robust = bool(len(ys) >= 2 and (t_yr > 0 or n_pos_years >= 5))
    gate1 = bool(d_mean > 0 and d_rw > 0 and robust)

    # ворота 2 (справка): ΔIC24 c1 vs G1 на return-базисе
    from nn_robot.data import hg_d0_stats as d0s  # noqa: E402
    fwd24 = np.asarray(np.load(D1_CACHE / "fwd24.f32.npy", mmap_mode="r"),
                       dtype=np.float64)
    ic_g1, _o1 = b2fg.ic_vector(G1_G, fwd24, WARMUP)
    ic_c1, _oc = b2fg.ic_vector(G_c1, fwd24, WARMUP)
    paired = b2fg.paired_by_year(ic_g1, ic_c1, np.array(
        [int(pd.Timestamp(d).year) for d in panel.slot_day], dtype=np.int64))
    # target-IC (score vs rank_trade) — диагностика согласованности таргета
    tgt_ic, _ot = b2fg.ic_vector(G_c1, tw["tgt"], WARMUP)

    out = {
        "ticket": TICKET, "step": "C1", "n_test_read": 0,
        "panel": {"n_slots": n_slots, "n_names": n_names,
                  "val_end": str(b1.VAL_END_B1.date()), "n_obs": n_obs},
        "model": {"kind": "xgb_rank_pairwise_trade_target", "cfg": CFG["tag"],
                  "axis": AXIS_C1["name"], "n_feat": int(X.shape[1]),
                  "n_seeds": a.seeds, "seed_start": a.seed_start,
                  "x90_sha256": x90_sha, "xgboost_version": xgboost_version},
        "label": tw["diag"],
        "parity": par,
        "sanity": {"replay_D1_seed0_max_abs_dG": replay_max,
                   "replay_ok": bool(replay_max <= 1e-6)},
        "ic24": {"G1": round(float(np.nanmean(ic_g1[_o1])), 4),
                 "c1": round(float(np.nanmean(ic_c1[_oc])), 4),
                 "target_ic_c1": round(float(np.nanmean(tgt_ic[_ot])), 4)},
        "paired_dIC24_C1_vs_G1": paired,
        "gate": {"verdict": bool(gate1),
                 "required": "Δmean>0 & Δr_w>0 & (год. t>0 | ≥5/7 лет)",
                 "d_mean_pct": round(d_mean, 4), "d_rw_bp": round(d_rw, 2),
                 "n_pos_years": n_pos_years, "n_years": len(ys),
                 "year_t": round(t_yr, 3) if np.isfinite(t_yr) else None,
                 "robust": bool(robust)},
        "book": {"policy": dict(b2book.CFG, cost_bp_side=b2book.COST_BP_SIDE,
                                risk_cap_nav=True, cash_break=True, rank_gate=True,
                                signed=True, liq=True),
                 "VAL_END_patch": "surge_judge_v6.VAL_END -> 2025-12-02 (n_test=0 audit)",
                 "rows": {
                     "G1": {"mean_pct": st_g1["mean_pct"], "r_w_bp": st_g1["r_w_bp"],
                            "n": int(st_g1["n"]), "T": st_g1["turnover_T_Nav_per_month"],
                            "cost": st_g1["cost"], "maxDD": st_g1["maxDD"],
                            "p5": st_g1["p5"], "worst": st_g1["worst"]},
                     "c1": {"mean_pct": st_c1["mean_pct"], "r_w_bp": st_c1["r_w_bp"],
                            "n": int(st_c1["n"]), "T": st_c1["turnover_T_Nav_per_month"],
                            "cost": st_c1["cost"], "maxDD": st_c1["maxDD"],
                            "p5": st_c1["p5"], "worst": st_c1["worst"]},
                     "c1nw": {"mean_pct": st_c1nw["mean_pct"], "r_w_bp": st_c1nw["r_w_bp"],
                              "n": int(st_c1nw["n"]), "T": st_c1nw["turnover_T_Nav_per_month"],
                              "cost": st_c1nw["cost"], "maxDD": st_c1nw["maxDD"],
                              "p5": st_c1nw["p5"], "worst": st_c1nw["worst"]},
                 },
                 "de": {"d_mean_pct": round(d_mean, 4), "d_rw_bp": round(d_rw, 2),
                        "n_pos_years": n_pos_years, "n_years": len(ys),
                        "year_t": round(t_yr, 3) if np.isfinite(t_yr) else None,
                        "direction": "improves" if gate1 else
                        ("improves_weak" if d_mean > 0 and d_rw > 0 else "worsens")},
                 "by_year": {"G1": {str(y): by_g1[str(y)] for y in range(2019, 2026)
                                    if str(y) in by_g1},
                             "c1": {str(y): by_c1[str(y)] for y in range(2019, 2026)
                                    if str(y) in by_c1},
                             "c1nw": {str(y): by_c1nw[str(y)] for y in range(2019, 2026)
                                      if str(y) in by_c1nw}}},
        "runtime": {"git_sha": git_rev(), "seed": a.seed_start,
                    "gpu_name": gpu0.get("name", "?"),
                    "total_elapsed_s": round(time.time() - t0, 1)},
    }
    REPORT_STEM.parent.mkdir(parents=True, exist_ok=True)
    REPORT_STEM.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    REPORT_STEM.with_suffix(".md").write_text(render_md(out), encoding="utf-8")
    print(json.dumps({"report": str(REPORT_STEM) + ".json", "n_test_read": 0,
                      "gate": gate1, "de": out["book"]["de"], "ic24": out["ic24"],
                      "parity_ok": par["ok"], "replay_max": replay_max,
                      "elapsed_s": out["runtime"]["total_elapsed_s"]},
                     ensure_ascii=False, indent=1))
    return 0


def render_md(out: dict) -> str:
    L = [
        f"# C1 — таргет = сделка, а не возврат (PLAN-20270101, {out['ticket']}, n_test=0)",
        "",
        f"- Панель **B1**: {out['panel']['n_slots']} слотов × {out['panel']['n_names']} имён, "
        f"≤ {out['panel']['val_end']} (adjusted, G3-маска, soft-247) · n_obs {out['panel']['n_obs']}.",
        f"- Модель: XGBoost `rank:pairwise` (query=слот), relevance = per-slot "
        f"`rank_pct_h24(r_mult_long)` — R-multiple под геометрией судьи v6 · "
        f"{out['model']['n_feat']} фич G1 (X90 == D1) · {out['model']['n_seeds']} сидов на руку · "
        f"CFG {out['model']['cfg']} · xgboost {out['model']['xgboost_version']}.",
        f"- X90 SHA256 `{out['model']['x90_sha256'][:16]}…` (бит-в-бит D1).",
        "",
        "### Метка-сделка (c1_labels; зеркало судьи v6: SL-first, gap-fill, "
        "H=24 own-бара, wall=48)",
        f"- {json.dumps({k: out['label'].get(k) for k in ('n_fin', 'n_sl', 'n_tp', 'n_time', 'p_tp_cond', 'time_fract', 'mean_r', 'sum_au')}, ensure_ascii=False)}",
        "",
        "### Паритет метки vs книга G1 (sanity; kill при skew)",
        f"- не-dstop сделок сравнено **{out['parity']['n_parity']}** · dstop {out['parity']['n_dstop']} "
        f"· tail {out['parity']['n_tail']} · несовпадений {out['parity']['n_mismatch']} · "
        f"max|raw_ret−r| **{out['parity']['max_raw_diff']}** · **PASS**",
        f"- replay D1 seed0 max|ΔG| = **{out['sanity'].get('replay_D1_seed0_max_abs_dG')}** "
        f"(треб ≤1e-6) · **{'PASS' if out['sanity'].get('replay_ok') else 'FAIL'}** (V4 env-pin).",
        "",
        "### IC24 (справка; return-базис, как D1)",
        f"- G1 {out['ic24']['G1']} · C1 {out['ic24']['c1']} · target-IC(C1-score, rank_trade) "
        f"{out['ic24']['target_ic_c1']}.",
        f"- парная ΔIC24 C1 vs G1: {out['paired_dIC24_C1_vs_G1'].get('all', {}).get('d_mean')} "
        f"(t {out['paired_dIC24_C1_vs_G1'].get('all', {}).get('t')}).",
        "",
        "### Ворота 1 — ΔEV-книга v6: C1(c AU) vs G1 (гейт: Δmean>0 & Δr_w>0 "
        "& (год. t>0 | ≥5/7 лет))",
        "| рука | mean %/мес | r_w бп | n | T | cost %/мес | maxDD | p5 | worst |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ("G1", "c1", "c1nw"):
        r = out["book"]["rows"][tag]
        L.append(f"| {tag} | {r['mean_pct']} | {r['r_w_bp']} | {r['n']} | {r['T']} | "
                 f"{r['cost']} | {r['maxDD']} | {r['p5']} | {r['worst']} |")
    de = out["book"]["de"]
    by = out["book"]["by_year"]
    yr_c1 = " ".join(f"{y}:{by['c1'][y].get('mean_pct')}" for y in ("2019", "2020", "2021",
                   "2022", "2023", "2024", "2025") if y in by["c1"])
    yr_g1 = " ".join(f"{y}:{by['G1'][y].get('mean_pct')}" for y in ("2019", "2020", "2021",
                   "2022", "2023", "2024", "2025") if y in by["G1"])
    L += [
        "",
        f"- Δ mean **{de['d_mean_pct']:+.3f} %/мес** · Δ r_w **{de['d_rw_bp']:+.2f} бп** · "
        f"годовая устойчивость {de['n_pos_years']}/{de['n_years']} лет (t {de['year_t']}) · "
        f"книга **{de['direction']}** · n_test=0 все руки.",
        f"- по-годовая mean %/мес — G1: {yr_g1}",
        f"- по-годовая mean %/мес — c1: {yr_c1}",
        "",
        "## Вердикт C1 (диагностика)",
        "- Пре-рег T-20270101-C1: гейт (книга improves + годовая устойчивость) — "
        f"**{'PASS' if out['gate']['verdict'] else 'FAIL'}**.",
        "- Если книга C1 улучшает G1 → C1 — носитель edge (сделочный таргет работает) → "
        "база C2 (мультитаск знак/квантили/P(TP)). Если не улучшает → таргет-сделка из той же "
        "X90 исчерпана, маршрут → каденция 30m/15m (широта, R1) / E1 — число, не стоп.",
        f"- `test` не читался (n_test=0); ворота/риск-лимиты/сплит не менялись.",
        "",
        "## Runtime",
        f"- git sha `{out['runtime']['git_sha']}` · seed {out['runtime']['seed']} · "
        f"GPU {out['runtime']['gpu_name']} · elapsed {out['runtime']['total_elapsed_s']}s",
        "- Политика книги: " + json.dumps(out["book"]["policy"], ensure_ascii=False),
        f"- патч VAL_END: {out['book']['VAL_END_patch']}",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
