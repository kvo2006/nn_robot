"""T-20261228-109 / AMEND-T109-B1 — Stage B GPU-фаза: обучение предиктора Y_book.

Протокол (пре-рег AMEND-T109-B1 в TRIALS, фиксирован ДО кода/прогона):

1. **Данные:** df-c1 (base+cal = 70 фич, frozen group.json/feature_names; no-test
   guard <= VAL_END 2025-04-23). Строки <-> (slot_row, name_col).
2. **Целевое на супервизию:** ``y_rank_b`` = per-slot pct-rank Y_book (0..1 по
   финитным ячейкам слота); Y_book — из B0 (`surge_b0_book_target_20261228`,
   геометрия судьи v5, frozen AMEND-B0).
3. **CV:** purged WFCV 8 (`make_folds` P1: purge_own=8, embargo_own=24; fold 0
   warm-up -> NaN); impute fold-train median (GBDT standardize=False / MLP z-score).
4. **Модель Primary:** ``b1m.fit_predict_gbdt_rank`` (engine auto -> xgboost CUDA,
   device='gpu', fail-fast; frozen B1 hp: LR .05, depth 6, mcw 200, ss .8, cs .8,
   400 деревьев, seed 0). **Fallback (условный, один):** ``sm.fit_predict_mlp_rank``
   (5 сидов, hidden 128, hp n_epochs 8 / lr 1e-3 / dropout .1, device gpu).
   Только один (primary первым) доходит до батареи. GPU обязателен (require_cuda).
5. **Скор:** OOF (фолды 1..7) -> `build_oof_score_matrix` -> (n_slots x m_names) float64
   -> npz key 'G' + provenance.
6. **Kill-гейт G-B1.1 (ДО батареи, val):** `D_book@8 > 0` И `CI LB > 0`
   (мера B0, seed 20261228, B=2000; отчёт k in 4/5/8). FAIL оба выстрела ->
   честный KILL_StageB (факты в EXP/VER 2/2) -> очередь L2/L3/L4/IV.
7. **Батарея (frozen, если G-B1.1 PASS):** `b.run_experiment(score_path, --placebo-n,
   n_workers)`; канон==RERUN байт-в-байт. Приёмка — gate+inner+NEXT T-109 (frozen;
   структурный кавеат val-mean 3.0 зафиксирован в B0, гейт НЕ меняется).
8. **test не читается** (audit n_test_days=0, fail-fast). Канон==RERUN.

Запуск (GPU):
  .\\scripts\\run.ps1 scripts/diag/surge_b1_book_train_20261228.py --out reports/surge-b1-book-train-20261228
  .\\scripts\\run.ps1 scripts/diag/surge_b1_book_train_20261228.py --out reports/surge-b1-book-train-20261228-rerun \\
      --compare reports/surge-b1-book-train-20261228
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

from nn_robot.models import hh_b1_gbdr_rank as b1m          # noqa: E402
from nn_robot.models import surge_model as sm                # noqa: E402
from nn_robot.models.tcn_v3 import cuda_available_torch      # noqa: E402
from nn_robot.data import hg_d3_cv as cvm                    # noqa: E402

from surge_p1_20261225 import (                              # noqa: F401,E402
    load_dataset, config_indices, make_folds,
)
import surge_b0_book_target_20261228 as B0                   # noqa: E402
import surge_cand2_accept_20261228 as b                      # noqa: E402
import surge_d0_20261224 as s0                               # noqa: E402

DS = ROOT / "data/processed/datasets/df-c1-20261225"
WARM_SCORE = ROOT / "reports/surge-b0-book-target-20261228-oracle.S.npz"
CFG = "+cal"                       # 70 = 62 base + 8 cal (frozen AMEND-B0/ADR-0053)
DV_K = 8                           # primary D_book@k для kill-гейта
KS = (4, 5, 8)
S_TOL = 1e-3                       # max|dS| допуск RERUN (GPU-движок)
N_EST = 400                        # n_estimators GBDT (frozen B1 hp, <= 400)
SMOKE_ESTS = 8                     # --smoke: plumbing-check (НЕ канон)
MLP_HP = {"n_epochs": 8, "lr": 1e-3, "dropout": 0.1}   # frozen fallback (точка сетки)
REQUIRE_GPU = True


_SHA_SKIP = ("elapsed_s", "generated_utc", "payload_sha256", "score_npz", "rerun")


def _sha_obj(obj):
    """Рекурсивно убирает недетерминированные поля (тайминги/пути/sha/rerun).

    Рекурсия по dict/list: канон==RERUN сравнивается по РЕЗУЛЬТАТУ, а не по
    стеновым часам или абсолютным путям к репорт-файлам.
    """
    if isinstance(obj, dict):
        return {k: _sha_obj(v) for k, v in obj.items() if k not in _SHA_SKIP}
    if isinstance(obj, list):
        return [_sha_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sha_obj(v) for v in obj]
    return obj


def payload_sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(_sha_obj(obj), sort_keys=True,
                                     ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


def per_slot_rank_pct(Ymat: np.ndarray, slot_row: np.ndarray,
                      name_col: np.ndarray) -> np.ndarray:
    """(n,) per-slot pct-rank Y_book по строкам df-c1: NaN где таргет NaN.

    Метод average-тиев (pandas groupby rank pct=True), монотонно 0..1 внутри слота.
    """
    out = np.full(len(slot_row), np.nan)
    v = Ymat[slot_row, name_col]
    fin = np.isfinite(v)
    if not fin.any():
        return out
    df = pd.DataFrame({"slot": slot_row[fin],
                       "v": v[fin].astype(np.float64)})
    pct = df.groupby("slot")["v"].rank(pct=True, method="average").to_numpy()
    out[fin] = pct
    return out


def gpu_ok() -> bool:
    return bool(cuda_available_torch())


def train_oof(Xc: np.ndarray, y_rank: np.ndarray, slot_row: np.ndarray,
              trained, *, which: str, n_est: int) -> tuple:
    """OOF-скор по внешним фолдам 1..7 (детерминированно)."""
    oof = np.full(len(Xc), np.nan, dtype=np.float64)
    metas = {}
    t0 = time.time()
    for f in trained:
        fold = int(f["fold"])
        trm = f["train_mask"] & np.isfinite(y_rank)
        evm = f["eval_mask"]
        if int(trm.sum()) == 0 or int(evm.sum()) == 0:
            raise AssertionError(f"fold {fold}: пустые train/eval маски")
        stats = cvm.fold_stats(Xc, trm)
        if which == "gbdt":
            Xp = cvm.impute(Xc, stats, standardize=False)
            preds, mt = b1m.fit_predict_gbdt_rank(
                Xp[trm], y_rank[trm], slot_row[trm], Xp[evm],
                n_estimators=n_est, seed=b1m.RANK_SEED,
                engine="auto", device="gpu")
        elif which == "mlp":
            Xp = cvm.impute(Xc, stats, standardize=True)
            preds, mt = sm.fit_predict_mlp_rank(
                Xp[trm], y_rank[trm], slot_row[trm], Xp[evm], MLP_HP,
                seeds=sm.SEEDS_MLP, device="gpu")
        else:
            raise ValueError(f"unknown model {which!r}")
        oof[evm] = np.asarray(preds, dtype=np.float64)
        metas[fold] = {"engine": mt.get("engine"), "device": mt.get("device"),
                       "groups": mt.get("groups"), "n_fit": mt.get("n_fit"),
                       "n_eval": int(evm.sum())}
        print(f"[B1] fold {fold} done: {mt.get('engine')}/{mt.get('device')} "
              f"groups {mt.get('groups')} n_fit {mt.get('n_fit')}", flush=True)
    return oof, metas, (time.time() - t0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "reports/surge-b1-book-train-20261228"))
    ap.add_argument("--model", choices=("gbdt", "mlp"), default="gbdt",
                    help="Primary gbdt (default) | fallback mlp (условно)")
    ap.add_argument("--no-battery", action="store_true",
                    help="только обучение + D_book kill-гейт (без батареи)")
    ap.add_argument("--compare", default=None,
                    help="stem RERUN для канон==RERUN-сравнения (payload + S)")
    ap.add_argument("--placebo-n", type=int, default=b.PLACEBO_N)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true",
                    help="plumbing-check: n_est=SMOKE_ESTS, без батареи (не канон)")
    ap.add_argument("--require-gpu", action="store_true", default=True,
                    help="fail-fast без CUDA (RULES 6)")
    a = ap.parse_args(argv)

    if REQUIRE_GPU and not gpu_ok():
        raise RuntimeError("B1: CUDA недоступна (RULES 6); тихий CPU запрещён")
    smoke = bool(getattr(a, "smoke", False))
    n_est = SMOKE_ESTS if smoke else N_EST
    if smoke:
        a.no_battery = True
    out = ROOT / pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)   # до записи score_npz (вложенные --out)
    t0 = time.time()

    # ---- данные df-c1 (frozen) -------------------------------------------------
    ds = load_dataset(DS)
    fn, grp = ds["feature_names"], ds["group"]
    cfg = config_indices(fn, grp)
    feat_idx = np.asarray(cfg[CFG], dtype=np.int64)
    if len(feat_idx) != 70:
        raise AssertionError(f"{CFG} != 70 фич (got {len(feat_idx)})")
    Xmem = ds["X"]                                # (n_obs, 103) memmap float32
    Xc = np.asarray(Xmem[:, feat_idx], dtype=np.float32).copy()
    slot_row = np.asarray(ds["slot_row"], dtype=np.int64)
    name_col = np.asarray(ds["name_col"], dtype=np.int64)
    index = ds["index"]
    n_slots, m_names = ds["n_slots"], ds["m_names"]

    # ---- панель/маски батареи (warm _shared валидным скором; G там не используем) -
    b._SCORE_PATH = str(WARM_SCORE)
    b._FIXTURE = None
    sh = b._shared()
    if not (sh["val_end"] == pd.Timestamp(s0.VAL_END)):
        raise AssertionError(f"val_end {sh['val_end']} != frozen {s0.VAL_END}")
    if (sh["n"], sh["m"]) != (int(n_slots), int(m_names)):
        raise AssertionError(f"панель {sh['n'], sh['m']} != df-c1 {n_slots, m_names}")
    n_test_days = int((sh["hidx_dt"] > sh["val_end"]).sum())
    if n_test_days != 0:
        raise AssertionError(f"n_test_days={n_test_days} != 0 (test читать запрещено, ADR-0044)")

    # ---- целевое супервизии ------------------------------------------------------
    Y_book = B0.build_y_book(sh)
    y_rank = per_slot_rank_pct(Y_book, slot_row, name_col)
    n_sup = int(np.isfinite(y_rank).sum())
    if n_sup < 100_000:
        raise AssertionError(f"мало супервизионных строк ({n_sup})")

    # ---- purged WFCV + OOF -------------------------------------------------------
    folds, trained = make_folds(index)
    oof, metas, t_train = train_oof(Xc, y_rank, slot_row, trained,
                                    which=a.model, n_est=n_est)
    S = b1m.build_oof_score_matrix(oof, slot_row, name_col, int(n_slots),
                                   int(m_names))

    prov = {"kind": f"B1 trained score ({a.model}) on Y_book",
            "ticket": "T-20261228-109/AMEND-B1", "key": "G",
            "cfg": CFG, "n_feat": int(len(feat_idx)),
            "target": "per-slot pct-rank Y_book", "model": a.model,
            "n_sup": int(n_sup), "shape": [int(n_slots), int(m_names)]}
    score_npz = out.parent / f"{out.name}.S.npz"
    np.savez(score_npz, G=np.asarray(S, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))

    # ---- RERUN-предпроверка S (до батареи): канон-файл кормит батарею -------------
    rerun_ctx = None
    battery_score = score_npz
    if a.compare:
        base = pathlib.Path(a.compare)
        base_p = json.loads(base.with_suffix(".payload.json").read_text(encoding="utf-8"))
        baseS = np.load(ROOT / base_p["score_npz"])["G"]
        curS = np.asarray(S, dtype=np.float64)
        if not np.array_equal(np.isfinite(curS), np.isfinite(baseS)):
            raise AssertionError("S finite-маски не совпадают (канон==RERUN)")
        both = np.isfinite(curS) & np.isfinite(baseS)
        dmax = float(np.max(np.abs(curS[both] - baseS[both])))
        if not np.isfinite(dmax) or dmax > S_TOL:
            raise AssertionError(f"S mismatch max|dS|={dmax:.3e} > {S_TOL}")
        # батарея кормится канон-файлом скора (байт-идентичен нашему) —
        # чтобы score_path в отчёте батареи совпал (и payload_sha256 был байт-идентичен)
        battery_score = ROOT / base_p["score_npz"]
        rerun_ctx = {"base": str(base), "max_dS": dmax}

    # ---- kill-гейт G-B1.1 (val, D_book) -------------------------------------------
    hidx_dt = sh["hidx_dt"]
    row_val = (hidx_dt > sh["train_end"]) & (hidx_dt <= sh["val_end"])
    ms_val = sh["M_BOTH"] & row_val
    d_rows = [{"model": a.model, **B0.d_book(S, Y_book, ms_val, int(k))}
              for k in KS]
    d8 = d_rows[KS.index(DV_K)]
    gate_d = bool(d8["d_book_bp"] is not None and d8["d_book_bp"] > 0
                  and d8["ci_lo"] is not None and d8["ci_lo"] > 0)

    # ---- frozen-батарея (если kill-гейт PASS) -------------------------------------
    battery = None
    if gate_d and not a.no_battery:
        b._shared.cache_clear()          # lru_cache накоплен с WARM_SCORE — сброс
        rep = b.run_experiment(score_path=str(battery_score), n_workers=a.n_workers,
                               use_pool=True, placebo_n=a.placebo_n)
        rep["payload_sha256"] = b.a1._payload_sha(rep)
        battery = {
            "payload_sha256": rep["payload_sha256"],
            "deployment": b.a1._py(rep["deployment"]),
            "book": b.a1._py(rep["canon"]["book"]),
            "segments": b.a1._py(rep["canon"]["segments"]),
            "ci_lb": rep["canon"]["ci"]["lb"],
            "placebo_p": rep["placebo"]["p_deployment"],
            "by_year": b.a1._py({kk: v["mean"] for kk, v in
                                 rep["canon"]["by_year"].items()}),
            "verdict": rep["verdict"],
            "audit": b.a1._py(rep["audit"]),
        }

    report = {
        "kind": "T-20261228-109/AMEND-T109-B1 Stage B GPU (candidate attempt on Y_book)",
        "model": a.model,
        "cfg": CFG, "n_feat": int(len(feat_idx)), "n_est": int(n_est),
        "target": "per-slot pct-rank Y_book (judge-v5 net, delay-7, sl 2%/2ATR, tp 4sl)",
        "mlp_hp": MLP_HP if a.model == "mlp" else None,
        "val_seg": f"[{s0.FIRST_VAL_DAY}, {s0.VAL_END}]",
        "n_sup": int(n_sup),
        "n_slots": int(n_slots), "m_names": int(m_names),
        "score_finite": int(np.isfinite(S).sum()),
        "score_npz": str(score_npz.relative_to(ROOT)),
        "train": {"elapsed_s": round(t_train, 1), "folds": metas},
        "d_book": d_rows,
        "kill_gate_G_B1_1": {
            "measure": f"D_book@{DV_K} val >0 and CI LB>0",
            "passed": gate_d, "d_book_bp": d8["d_book_bp"],
            "ci_lo": d8["ci_lo"], "n_slots": d8["n_slots"]},
        "battery": battery,
        "n_test_days": int(n_test_days),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report["payload_sha256"] = payload_sha(report)

    # ---- RERUN-сравнение (канон==RERUN) -------------------------------------------
    if a.compare:
        base_b = base_p.get("battery")
        batt_ok = bool((base_b is None and battery is None)
                       or (isinstance(base_b, dict) and battery is not None
                           and base_b.get("payload_sha256")
                           == battery["payload_sha256"]))
        if not batt_ok:
            raise AssertionError("battery payload_sha256 mismatch (канон==RERUN)")
        if payload_sha(base_p) != report["payload_sha256"]:
            raise AssertionError(f"payload mismatch: {payload_sha(base_p)} "
                                 f"!= {report['payload_sha256']}")
        report["rerun"] = {**rerun_ctx, "payload_matches": True,
                           "battery_payload_matches": batt_ok}

    # ---- write reports ------------------------------------------------------------
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# T-20261228-109/AMEND-B1 — Stage B GPU ({a.model}) на Y_book",
          f"payload `{report['payload_sha256'][:8]}…` | model {a.model} | "
          f"фич {CFG}={report['n_feat']} | n_sup {n_sup} | val "
          f"{report['val_seg']} | n_test_days 0",
          "",
          "## D_book@k (val) kill-гейт G-B1.1 → бп",
          "| model | k | D_book | CI | n_slots |", "|---|---|---|---|---|"]
    for r in d_rows:
        md.append(f"| {r['model']} | {r['k']} | {r['d_book_bp']} | "
                  f"{r['ci_lo']}…{r['ci_hi']} | {r['n_slots']} |")
    md.append(f"- G-B1.1 (D_book@{DV_K} > 0 ∧ CI LB > 0): "
              f"{'PASS' if gate_d else 'FAIL'}")
    if battery:
        md.append("")
        md.append("## Frozen-battery (G = B1 score)")
        md.append(f"- payload `{battery['payload_sha256']}` · deployment "
                  f"`{json.dumps(battery['deployment'], ensure_ascii=False)}`")
        md.append(f"- book `{json.dumps(battery['book'], ensure_ascii=False)}`")
        md.append(f"- segments `{json.dumps(battery['segments'], ensure_ascii=False)}` · "
                  f"CI LB {battery['ci_lb']} · placebo p {battery['placebo_p']}")
        md.append(f"- by_year `{json.dumps(battery['by_year'], ensure_ascii=False)}` · "
                  f"verdict {battery['verdict']}")
    if a.compare:
        md.append(f"- RERUN==канoн: payload ✓, max|dS| "
                  f"{report['rerun']['max_dS']}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({**{k: report[k] for k in
                         ("payload_sha256", "model", "n_sup", "score_finite")},
                      "d_book": d_rows,
                      "kill_gate_G_B1_1": report["kill_gate_G_B1_1"],
                      "battery": battery,
                      "elapsed_s": report["elapsed_s"]}, ensure_ascii=False))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"), "score", score_npz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
