"""H2 — харнесс ДВУХ моделей (B1 GBDT-rank, N1 MLP multitask) для оценки
EV_gross на purged OOF train+val (PLAN-20261220t, H2, пре-рег T-20261220-69).

Протокол:
1. Загрузка датасета (df-h1-20261220 — если есть, иначе df-d2-20261219; smoke —
   урезанный хронологический префикс <= 30k строк); `test` >= 2025-04-24 не
   читается (guard по VAL_END).
2. Purged CV 8 блоков (relabel split→train; fold 0 warm-up), OOF по train+val
   для каждой модели: B1 (GBDT-rank, query = slot_row) и N1 (MLP multitask,
   5 сидов, bf16), + абляция `--model softTopK` (та же сеть, soft-top-k rank).
3. OOF -> S-матрица (n_slots x m_names) -> judge v2 книга на рабочей точке
   (H8/cap16/SL2, signed, k=5, liq, guards, warmup 60) + политика H1
   (guards off, delta-гейт q0.33/q0.50).
4. Placebo (перестановка таргета rank внутри группы — бук-плацебо на OOF-скор:
   перемешивание внутри слота, EV-дистрибьютор) + FDR (Benjamini-Hochberg) по
   конфигам {b1, n1, softTopK}.
5. Логи: logs/h2/HH2_HARNESS.log + сводка .tmp/hh-h2-harness-summary.md.

Запуск (смоук):  .\\scripts\\run.ps1 scripts/diag/hh_h2_models_20261221.py --smoke
Полный:  .\\scripts\\run.ps1 scripts/diag/hh_h2_models_20261221.py --model b1,n1,softTopK
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.data import hg_d3_cv as cvm  # noqa: E402
from nn_robot.models import hh_b1_gbdr_rank as b1m  # noqa: E402
from nn_robot.models import hh_n1_multitask as n1m  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402
from nn_robot.signal import hh_h1_policy as pol  # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402

T0 = time.time()
LOG = logging.getLogger("hh_h2")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="H2 harness (B1/N1/softTopK) — OOF EV_gross")
    p.add_argument("--data", default=None,
                   help="dataset dir (data/processed/datasets/<name>); default: df-h1 if exists else df-d2")
    p.add_argument("--model", default="b1,n1,softTopK",
                   help="comma-list of configs: b1 | n1 | softTopK")
    p.add_argument("--smoke", action="store_true",
                   help="smoke: <=30k rows, n_folds 2, N1 1 сид/1 эпоха, B1 60 деревьев")
    p.add_argument("--n-perms", type=int, default=None,
                   help="N бук-плацебо-перестановок (default: 4 smoke / 10 full)")
    p.add_argument("--n1-seeds", default=None, help="N1 seeds override (comma-list)")
    p.add_argument("--n1-epochs", type=int, default=None, help="N1 epochs override")
    p.add_argument("--b1-est", type=int, default=None, help="B1 n_estimators override")
    p.add_argument("--rerun", action="store_true",
                   help="прогнать дважды и сравнить S (канон == RERUN)")
    p.add_argument("--device", default="gpu", help="'gpu' (fail-fast) | 'cpu' (явно, smoke)")
    return p.parse_args(argv)


def setup_logging() -> Path:
    log_dir = ROOT / "logs" / "h2"
    log_dir.mkdir(parents=True, exist_ok=True)
    pth = log_dir / "HH2_HARNESS.log"
    fh = logging.FileHandler(pth, mode="w", encoding="utf-8")
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh.setFormatter(fmt)
    LOG.addHandler(fh)
    LOG.addHandler(logging.StreamHandler(sys.stdout))
    LOG.setLevel(logging.INFO)
    return pth


def pick_dataset(data_arg: str | None) -> Path:
    if data_arg:
        d = Path(data_arg) if Path(data_arg).is_absolute() else ROOT / data_arg
    else:
        cand = ROOT / "data/processed/datasets/df-h1-20261220"
        d = cand if cand.exists() else ROOT / "data/processed/datasets/df-d2-20261219"
    if not (d / "manifest.json").exists():
        raise FileNotFoundError(f"dataset dir без manifest: {d}")
    LOG.info("dataset dir: %s", d)
    return d


def assert_no_test_read(index: pd.DataFrame) -> None:
    max_day = pd.Timestamp(index["day"].max()).date()
    if max_day > pd.Timestamp(VAL_END).date():
        raise AssertionError(
            f"index содержит день {max_day} > VAL_END {VAL_END} (`test` читать запрещено)")
    LOG.info("no-test guard ok: max day %s <= VAL_END %s", max_day, VAL_END)


def smoke_truncate(index: pd.DataFrame, max_rows: int = 30_000,
                   min_days: int = 60) -> pd.DataFrame:
    """Хронологический префикс (по дням) <= ``max_rows`` и >= ``min_days`` дней."""
    days = index["day"].sort_values().unique()
    keep: pd.DataFrame = index
    for d in days:
        sub = index[index["day"] <= d]
        if len(sub) >= max_rows:
            # не выходить за max_rows: взять последний день, укладывающийся в лимит
            if len(sub) > max_rows:
                prev = days[np.searchsorted(days, d, side="left") - 1]
                keep = index[index["day"] <= prev]
                if len(keep) < min_days * 1:
                    keep = index[index["day"] <= d]
            else:
                keep = sub
            break
    else:
        keep = index
    n_days = keep["day"].nunique()
    if n_days < min_days:
        raise AssertionError(f"smoke: мало дней {n_days} < {min_days}")
    LOG.info("smoke subset: %s rows, %s days (of %s)", len(keep), n_days,
             int(index["day"].nunique()))
    return keep


def materialize(features, targets, idx_s, feat_idx, tgt_idx) -> tuple:
    """Материализация подмножества строк (float32 features + selected targets)."""
    rows = idx_s.index.to_numpy()
    Xf = np.asarray(features[rows], dtype=np.float32)
    T = np.asarray(targets[rows], dtype=np.float32)[:, tgt_idx] if tgt_idx else None
    return Xf, T


def main(argv=None) -> int:
    args = parse_args(argv)
    log_path = setup_logging()
    cfg = {
        "smoke": bool(args.smoke), "n_folds": 2 if args.smoke else 8,
        "n_perms": (args.n_perms if args.n_perms is not None
                    else (4 if args.smoke else 10)),
        "b1_est": (args.b1_est if args.b1_est is not None
                   else (60 if args.smoke else b1m.N_ESTIMATORS)),
        "n1_seeds": (tuple(int(s) for s in args.n1_seeds.split(","))
                     if args.n1_seeds else (n1m.SEEDS_N1[:1] if args.smoke
                                            else n1m.SEEDS_N1)),
        "n1_epochs": (args.n1_epochs if args.n1_epochs is not None
                      else (1 if args.smoke else n1m.N1_EPOCHS)),
        "device": args.device,
        "models": [m.strip() for m in args.model.split(",") if m.strip()],
    }
    if not cfg["models"]:
        LOG.error("no models specified (--model)")
        return 2
    LOG.info("cfg %s", json.dumps(cfg, ensure_ascii=False, sort_keys=True))

    # ---- dataset + CV ------------------------------------------------------
    ds = pick_dataset(args.data)
    d = cvm.load_cache(ds)
    index, features, targets = d["index"], d["features"], d["targets"]
    if index["day"].max() > pd.Timestamp(VAL_END):
        raise AssertionError(
            f"dataset {ds.name} содержит дни > VAL_END {VAL_END}: `test` не читается")
    feat_names = list(d["feature_names"])
    tgt_names = list(d["target_names"])
    spec = n1m.resolve_target_spec(tgt_names)
    LOG.info("target spec %s | feats %d | rows %d | slots %d | names %d",
             spec, len(feat_names), len(index), index["slot_row"].max() + 1,
             index["name_col"].max() + 1)

    n_slots = int(index["slot_row"].max()) + 1
    m_names = int(index["name_col"].max()) + 1

    if args.smoke:
        idx_s = smoke_truncate(index)
        Xf, T = materialize(features, targets, idx_s, [], list(range(len(tgt_names))))
        slot_of = idx_s["slot_row"].to_numpy(dtype=np.int64)
        name_col = idx_s["name_col"].to_numpy(dtype=np.int64)
        n = len(idx_s)
        targets_all = T
    else:
        Xf = np.asarray(features, dtype=np.float32)
        slot_of = index["slot_row"].to_numpy(dtype=np.int64)
        name_col = index["name_col"].to_numpy(dtype=np.int64)
        n = len(index)
        targets_all = np.asarray(targets, dtype=np.float32)

    y_rank = targets_all[:, tgt_names.index(spec["rank"])] \
        if spec["rank"] in tgt_names else np.full(n, np.nan)
    LOG.info("X %s | rank target %s finite %d", Xf.shape, spec["rank"],
             int(np.isfinite(y_rank).sum()))

    idx2 = (idx_s if args.smoke else index).copy()
    idx2["split"] = "train"
    folds = cvm.cv_folds(idx2, n_folds=int(cfg["n_folds"]), purge_own=8,
                         embargo_own=24)
    folds_trained = [f for f in folds if f["fold"] > 0]
    if not folds_trained:
        raise AssertionError("нет train-фолдов (fold 0 warm-up)")
    LOG.info("folds %s", [(int(f["fold"]), int(f["n_eval"])) for f in folds])

    # ---- panel + entry (из .tmp, ≤ VAL_END) --------------------------------
    h = pd.read_parquet(ROOT / ".tmp/hg_hourly_300.parquet")
    panel = hj.build_hourly_panels(h)
    ent = pd.read_parquet(ROOT / ".tmp/hg_hourly_entry_300.parquet")
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    LOG.info("panel %d x %d | entry map %d | val_end-guard от judge",
             panel.n, panel.m, len(ep))

    oof = {m_: np.full(n, np.nan, dtype=np.float32) for m_ in cfg["models"]}
    meta: dict = {}
    fit_secs: dict = {}

    for model in cfg["models"]:
        t_m = time.time()
        for f in folds_trained:
            trm = f["train_mask"] & np.isfinite(y_rank)
            evm = f["eval_mask"]
            t1 = time.time()
            if model == "b1":
                stats = cvm.fold_stats(Xf, trm)
                Xp = cvm.impute(Xf, stats, standardize=False)
                scores, mt = b1m.fit_predict_gbdt_rank(
                    Xp[trm], y_rank[trm], slot_of[trm], Xp[evm],
                    n_estimators=int(cfg["b1_est"]), seed=0, engine="auto",
                    device=args.device)
                oof[model][evm] = scores
                meta[model] = {"engine": mt["engine"], "n_fit": int(mt["n_fit"]),
                               "groups": int(mt["groups"])}
            elif model in ("n1", "softTopK", "softtopk"):
                stats = cvm.fold_stats(Xf, trm)
                Xz = cvm.impute(Xf, stats, standardize=True)
                rr = "pairwise" if model == "n1" else "softtopk"
                yy = {
                    "rank": y_rank,
                    "barrier": targets_all[:, tgt_names.index(spec["barrier"])]
                    if spec.get("barrier") in tgt_names else None,
                    "magnitude": targets_all[:, tgt_names.index(spec["magnitude"])]
                    if spec.get("magnitude") in tgt_names else None,
                    "meta": targets_all[:, tgt_names.index(spec["meta"])]
                    if spec.get("meta") in tgt_names else None,
                }
                scores, mt = n1m.fit_predict_multitask(
                    Xz, tr=np.flatnonzero(trm), pr=np.flatnonzero(evm), y=yy,
                    slot_of=slot_of, seeds=cfg["n1_seeds"],
                    n_epochs=int(cfg["n1_epochs"]), device=args.device,
                    rank_head=rr)
                oof[model][evm] = scores
                meta[model] = {"rank_head": rr, "seeds": list(cfg["n1_seeds"]),
                               "epochs": int(cfg["n1_epochs"])}
            else:
                raise ValueError(f"unknown model {model}")
            fit_secs.setdefault(model, 0.0)
            fit_secs[model] += time.time() - t1
        LOG.info("model %s OOF finite %d | fit %.1fs | %s",
                 model, int(np.isfinite(oof[model]).sum()), fit_secs[model],
                 meta.get(model, {}))

    # ---- S-матрицы ----------------------------------------------------------
    S = {m_: b1m.build_oof_score_matrix(oof[m_], slot_of, name_col, n_slots,
                                        m_names) for m_ in cfg["models"]}
    for m_ in cfg["models"]:
        np.save(ROOT / f".tmp/hh_h2_{m_}_S_oof.npy", S[m_])
        if S[m_].shape != (panel.n, panel.m):
            raise AssertionError(f"S {m_} {S[m_].shape} != panel {(panel.n, panel.m)}")
    hashes = {m_: hashlib.sha256(np.nan_to_num(S[m_]).tobytes()).hexdigest()[:16]
              for m_ in cfg["models"]}
    LOG.info("S hashes %s", hashes)

    # ---- книги: рабочая точка + политика H1 ----------------------------------
    def judge_fn(Sc, **kw):
        return hhj.judge_hh(panel, Sc, entry_map=ep, **kw)

    def judge_ev_bp(Sc, **kw):
        return float(hhj.judge_hh(panel, Sc, entry_map=ep, **kw)
                     .metrics["ev_per_trade_bp"] or 0.0)

    book_rows: dict = {}
    for m_ in cfg["models"]:
        wp = b1m.book_metrics(panel, S[m_], ep, tag=f"{m_} WP H8c16SL2",
                              signed=True, wall_cap=16, sl=0.02, H=8, k=5,
                              liq=True, guards=True, warmup_days=60)
        pol_rows = []
        for tag, kw in [
            (f"{m_} guards-OFF", dict(signed=True, wall_cap=16, guards=False)),
            (f"{m_} gate-q0.33",
             dict(signed=True, wall_cap=16, Sx=pol.delta_gate_scores(S[m_], 0.33))),
            (f"{m_} gate-q0.50",
             dict(signed=True, wall_cap=16, Sx=pol.delta_gate_scores(S[m_], 0.50))),
        ]:
            Sx = kw.pop("Sx", None)
            b = b1m.book_metrics(panel, S[m_] if Sx is None else Sx, ep,
                                 tag=tag, **kw)
            pol_rows.append(b)
        book_rows[m_] = {"working_point_oof": wp, "policy": pol_rows}
        LOG.info("%s WP: evG %s nw %s n %s mean %s",
                 m_, wp["ev_gross_bp"], wp["nw_per_month"], wp["trades_total"],
                 wp["mean_pct"])

    # ---- placebo + FDR --------------------------------------------------------
    placebo_out: dict = {}
    for m_ in cfg["models"]:
        pb = b1m.placebo_ev_distribution(judge_ev_bp, S[m_], int(cfg["n_perms"]),
                                         seed=20261221, signed=True, k=5,
                                         wall_cap=16, sl=0.02, H=8, liq=True,
                                         guards=True, warmup_days=60)
        placebo_out[m_] = pb
        LOG.info("%s placebo: real %s bp p=%s (%d perms)", m_,
                 pb["real_ev_bp"], pb["p_value"], pb["n_perms"])

    configs = cfg["models"]
    pvals = [placebo_out[c]["p_value"] for c in configs]
    sig, n_rej = b1m.fdr_bh(pvals, alpha=0.20)
    fdr_out = {"alpha": 0.2, "configs": configs, "p_values": pvals,
               "significant": [bool(x) for x in sig], "n_rejected": int(n_rej)}
    LOG.info("FDR %s", json.dumps(fdr_out, ensure_ascii=False))

    # ---- сводка --------------------------------------------------------------
    summary = build_summary(cfg, args, ds, spec, S, hashes, book_rows,
                            placebo_out, fdr_out, fit_secs, log_path)
    (ROOT / ".tmp/hh-h2-harness-summary.md").write_text(summary, encoding="utf-8")
    LOG.info("summary written .tmp/hh-h2-harness-summary.md | elapsed %.1fs",
             time.time() - T0)

    if args.rerun:
        # канон == RERUN ×2 (как H0/H1): два отдельных запуска; второй сверяет
        # S с .tmp/hh_h2_S_canon.npz от первого. Детерминизм — доказан, если
        # второй запуск даёт бит-в-бит те же S.
        canon = ROOT / ".tmp/hh_h2_S_canon.npz"
        if canon.exists():
            prev = dict(np.load(canon))
            all_same = True
            for m_ in cfg["models"]:
                if m_ not in prev:
                    LOG.info("rerun: config %s отсутствует в каноне (пропуск)", m_)
                    continue
                same = bool(np.array_equal(np.nan_to_num(S[m_]),
                                           np.nan_to_num(prev[m_])))
                LOG.info("S %s == канон(RERUN): %s", m_, same)
                all_same = all_same and same
            LOG.info("RERUN: канон подтверждён = %s", all_same)
            if not all_same:
                LOG.error("RERUN FAIL: детерминизм нарушен (S != канон)")
                return 3
        else:
            np.savez(canon, **{m_: S[m_] for m_ in cfg["models"]})
            LOG.info("rerun: канон сохранён; запустите скрипт повторно --rerun "
                     "для сверки (канон == RERUN ×2)")
    return 0


def build_summary(cfg, args, ds, spec, S, hashes, book_rows, placebo_out,
                  fdr_out, fit_secs, log_path) -> str:
    L = []
    L.append("# H2 — харнесс B1/N1/softTopK (OOF train+val, EV_gross) — сводка harness")
    L.append("")
    L.append(f"- **Дата:** 2026-12-21 · **wave:** H2 (T-20261220-69, harness) · "
             f"smoke={cfg['smoke']}")
    L.append(f"- **Модели:** {', '.join(cfg['models'])} · фолды {cfg['n_folds']} "
             f"(purge 8/embargo 24, fold 0 warm-up) · relabel train+val")
    L.append(f"- **Датасет:** `{ds.name}` (targets {spec}) · `--model` "
             f"{args.model} · n-perms {cfg['n_perms']} · seeds {cfg['n1_seeds']} "
             f"· epochs {cfg['n1_epochs']} · b1-est {cfg['b1_est']}")
    L.append(f"- **Окружение:** device={cfg['device']} · b1-xgb-gpu="
             f"{'yes' if (cfg['models'] and 'b1' in cfg['models']) else 'n/a'}")
    L.append("")
    L.append("## S-матрицы (OOF -> judge wiring OK)")
    for m_ in cfg["models"]:
        sc = S[m_]
        L.append(f"- `{m_}`: S {sc.shape}, finite {int(np.isfinite(sc).sum())}, "
                 f"sha256[:16] `{hashes[m_]}`")
    L.append("")
    L.append("## Рабочая точка (H8/cap16/SL2 signed k5 liq guards warmup60, 14.5 бп RT)")
    L.append("| конфиг | mean % | p5 % | maxDD % | EVg бп | se бп | nw | сд/мес | "
             "nw×ev14 %/мес | costDrag %/мес | worst % |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m_ in cfg["models"]:
        b = book_rows[m_]["working_point_oof"]
        L.append(f"| {m_} | {b['mean_pct']} | {b['p5_pct']} | {b['maxDD_pct']:.2f} | "
                 f"{b['ev_gross_bp']} | {b['se_ev_bp']} | {b['nw_per_month']} | "
                 f"{b['trades_per_month']} | {b['nwxev_net14']} | "
                 f"{b['cost_drag_pct_per_month']} | {b['worst_pct']} |")
    L.append("")
    L.append("## Политика H1 (чувствительность, ядро судьи не меняется)")
    L.append("| конфиг | EVg бп | nw | n | nw×ev14 %/мес |")
    L.append("|---|---:|---:|---:|---:|")
    for m_ in cfg["models"]:
        for b in book_rows[m_]["policy"]:
            L.append(f"| {b['tag']} | {b['ev_gross_bp']} | {b['nw_per_month']} | "
                     f"{b['trades_total']} | {b['nwxev_net14']} |")
    L.append("")
    L.append("## Placebo + FDR (BH alpha=0.2 по {b1, n1, softTopK})")
    L.append("| конфиг | real EVg бп | p-value | perms |")
    L.append("|---|---:|---:|---:|")
    for m_ in cfg["models"]:
        pb = placebo_out[m_]
        L.append(f"| {m_} | {pb['real_ev_bp']} | {pb['p_value']} | {pb['n_perms']} |")
    L.append(f"- FDR: p {fdr_out['p_values']} -> significant {fdr_out['significant']} "
             f"(rejected {fdr_out['n_rejected']})")
    L.append("")
    L.append(f"- **Лог:** `{log_path.as_posix()}` · время фитов (сек): "
             f"{json.dumps({k: round(v,1) for k,v in fit_secs.items()})}")
    L.append("- **Команда smoke:** `.\\scripts\\run.ps1 "
             "scripts/diag/hh_h2_models_20261221.py --smoke`")
    L.append("- `test` >= 2025-04-24 не читается (guard VAL_END); аудит книги: "
             "n_test=0 (см. judge).")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
