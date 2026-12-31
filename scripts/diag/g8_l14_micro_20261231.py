r"""L14 — df-c1 микроструктура (20 фич) на канон-инструменте (T-20261231-L14).

Гипотеза (пре-рег TRIALS T-20261231-L14, ДО прогона): PLAN-20261230 §0.4 — df-c1 (20 micro-фич) была
измерена «не тем прибором» (blend-IC λ=0.1) и закрыта; на dividend-adjusted цене и денежной метрике
(судья v6, cost 7.25) НЕ перемерялась. L14 — единственный новый-информационный рычаг (ADR-0068):
добавка микроструктуры (base 62 = df-h1 parity → +20 micro → +13 cross → +8 cal) на канон-таргете
``trend_ret_8``/гриде g5/фолдах cvext/судье v6 — всё бит-в-бит N5. Честное ожидание — FAIL
(IC 0.01–0.05 — узкое место, 5 подтверждений ADR-0081…0084), но категория закрывается числом.

Дизайн (фиксирован ДО прогона):
  - Субстрат: frozen ``df-c1-20261225`` (payload c9d657d1…, 103 фичи, 1 197 785 obs), замаскирован на
    канон-грид g5 (g5 ⊂ df-c1 на (slot,name), лишние 80 cells отброшены → 1 197 705, 1:1 сравнение книг)
    в порядок строк g5 (feats реиндексируются через (slot,name) lookup).
  - Таргет: канон ``trend_ret_8`` (g5-20261230, adjusted), отображён по (slot,name).
  - Фолды: g5-20261230-cvext fold 1..7; протокол idem ``g5_target_train.score_axis``
    (PIT train-медиана impute, early-stop, seed 20261230); GBDT ``xgb_md6_lr03_n800`` (CUDA).
  - Руки (features only):
      C  base62 (df-h1 parity) — контроль-субстрат
      M  base+micro = 82           — главный тест
      X  base+micro+cross = 95
      F  full = 103
  - Оценка: судья v6 канон N5 (g8_n5_book.book_raw, k4/H24/dec .65/floor −2%/guards/TP=4SL/rank_gate,
    cost 7.25) + IC h8/h24 + эпохи 2019–23 vs 2024–25 + by-year + corr(|G|, rv_60).
  - Контроль-эталон: canonical ``trend_ret_8_xgb_md6_lr03_n800.S`` mean 0.927/r_w 36.41/IC24 0.01886.

Ворота (пре-рег): рука-гипотеза (M/X/F) CONFIRMED ⇔ mean ≥ 0.927 ∧ IC_h24 ≥ 0.01886 ∧
r_w ≥ 36.41; контроль C (субстрат base62-raw) из CONFIRMED исключён (диагностика субстрата,
как в L13). CONFIRMED → повтор N5 → N6 (ADR-0044). Ни одна — FAIL → ADR-0085. test не читается (n_test=0).

Запуск:
    .\scripts\run.ps1 scripts\diag\g8_l14_micro_20261231.py [--smoke]
Отчёт: reports/g8-l14-micro-20261231.{json,md}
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

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

G5T = ROOT / "scripts/diag/g5_target_train_20261230.py"
G6 = ROOT / "scripts/diag/g6_train_eval_20261230.py"
N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
CANON_SCORE = ROOT / "reports/_ver_a1_g5t-scores/trend_ret_8_xgb_md6_lr03_n800.S.npz"
SCORES_DIR = ROOT / "reports/_ver_a1_l14-scores"
REPORT = ROOT / "reports/g8-l14-micro-20261231"

DFC_DIR = ROOT / "data/processed/datasets/df-c1-20261225"
SEED = 20261231
CFG_XGB = dict(max_depth=6, eta=0.03, min_child_weight=200, n_estimators=800,
               subsample=0.8, colsample_bytree=0.8)
N1 = dict(mean=0.927, r_w=36.41, ic24=0.01886)
GROUP_ORDER = ["base", "micro", "cross", "cal"]
ARMS = {
    "C": dict(tag="C_base62", kind="dfc", groups=("base",)),
    "M": dict(tag="M_base_micro82", kind="dfc", groups=("base", "micro")),
    "X": dict(tag="X_base_micro_cross95", kind="dfc", groups=("base", "micro", "cross")),
    "F": dict(tag="F_full103", kind="dfc", groups=("base", "micro", "cross", "cal")),
    # A — изолированный тест микроструктуры НА КАНОН-БАЗИСЕ (PLAN §0.4, AMEND-1):
    # канонические adjusted-фичи g5 (51) + микро df-c1 (20, frozen raw) = 71.
    "A": dict(tag="A_canon_micro71", kind="canon_micro"),
}
HYP_ARMS = ("M", "X", "F", "A")     # руки-гипотезы CONFIRMED; контроль C исключён


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_g5t = _gte = _n5 = None


def g5t():
    global _g5t
    if _g5t is None:
        _g5t = _import(G5T, "g5_target_train_20261230")
    return _g5t


def gte():
    global _gte
    if _gte is None:
        _gte = _import(G6, "g6_train_eval_20261230")
    return _gte


def n5mod():
    global _n5
    if _n5 is None:
        _n5 = _import(N5, "g8_n5_book_20261231")
    return _n5


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(x) for x in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def _nvidia() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True)
        parts = [p.strip() for p in out.stdout.split(",")]
        return {"name": parts[0] if parts else "",
                "mem_used_mb": float(parts[2]) if len(parts) > 2 else None,
                "util_pct": float(parts[3]) if len(parts) > 3 else None}
    except Exception:  # noqa: BLE001
        return {"line": "nvidia-smi unavailable"}


def load_dfc_on_g5_grid(g5_data: dict) -> dict:
    """df-c1 фичи (103) в порядке строк g5 (1 197 705) по (slot,name) lookup + классификация групп.

    Возвращает: X_dfc (n_g5, 103) float32, feature_names, group_of (list 103), rv60 (n_g5,),
    и sanity-диагностику (как хорошо маскируется).
    """
    man = json.loads((DFC_DIR / "manifest.json").read_text("utf-8"))
    n_obs = int(man["N_obs"])
    n_feat = int(man["n_features"])
    Xm = np.memmap(DFC_DIR / "features.raw", dtype=np.float32, mode="r",
                   shape=(n_obs, n_feat))
    idx = pd.read_parquet(DFC_DIR / "index.parquet")
    fnames = json.loads((DFC_DIR / "feature_names.json").read_text("utf-8"))
    group = json.loads((DFC_DIR / "group.json").read_text("utf-8"))
    assert len(fnames) == n_feat, f"feature_names {len(fnames)} != {n_feat}"

    # (slot,name) -> dfc row
    pair = idx["slot_row"].to_numpy(np.int64) * 100000 + idx["name_col"].to_numpy(np.int64)
    lookup = {int(k): int(i) for i, k in enumerate(pair.tolist())}
    del pair

    # g5 rows -> dfc rows
    g = g5_data
    g_pair = g["slot_row"] * 100000 + g["name_col"]
    rows = np.asarray([lookup[int(k)] for k in g_pair.tolist()], dtype=np.int64)

    X = np.asarray(Xm[rows], dtype=np.float32)          # (n_g5, 103)
    fmap = {n: i for i, n in enumerate(fnames)}
    rv_col = fmap["rv_60"]
    rv60 = np.asarray(X[:, rv_col], dtype=np.float64)
    group_of = [group.get(n, "base") for n in fnames]
    return dict(X=X, feature_names=fnames, group_of=group_of,
                rv60=rv60, n_dfc_obs=n_obs, n_g5_obs=int(g["n_obs"]),
                payload_sha256=man["payload_sha256"])


def arm_dataset(g5_data: dict, dfc: dict, groups: tuple) -> dict:
    sel = [i for i, grp in enumerate(dfc["group_of"]) if grp in groups]
    fnames = [dfc["feature_names"][i] for i in sel]
    X = dfc["X"][:, sel]                     # dfc["X"] — уже ndarray; list-index ok
    ti = g5_data["target_names"].index("trend_ret_8")
    y = np.asarray(g5_data["Y"][:, ti], dtype=np.float32).reshape(-1, 1)
    return dict(
        index=g5_data["index"], slot_row=g5_data["slot_row"], name_col=g5_data["name_col"],
        day=g5_data["day"], X=np.ascontiguousarray(X, dtype=np.float32), Y=y,
        folds=g5_data["folds"], n_features=X.shape[1], n_targets=1,
        n_obs=int(g5_data["n_obs"]), feature_names=fnames, target_names=["trend_ret_8"],
        payload_sha256=g5_data["payload_sha256"],
        cvext_payload_sha256=g5_data["cvext_payload_sha256"],
    )


def canon_micro_dataset(g5_data: dict, dfc: dict) -> dict:
    """Арм A (AMEND-1, PLAN §0.4) — микроструктура НА КАНОН-БАЗИСЕ.

    Канонические adjusted-фичи g5 (51) + микро-фичи df-c1 (20, frozen raw) = 71.
    dfc["X"] уже в порядке строк g5 (маскирование в load_dfc_on_g5_grid) → hstack по строкам.
    """
    micro_sel = [i for i, grp in enumerate(dfc["group_of"]) if grp == "micro"]
    Xg = np.asarray(g5_data["X"], dtype=np.float32)          # (n, 51) adjusted
    Xm = np.asarray(dfc["X"])[:, micro_sel]                   # (n, 20) micro (raw)
    X = np.ascontiguousarray(np.hstack([Xg, Xm]), dtype=np.float32)
    fnames = list(g5_data["feature_names"]) + [dfc["feature_names"][i] for i in micro_sel]
    ti = g5_data["target_names"].index("trend_ret_8")
    y = np.asarray(g5_data["Y"][:, ti], dtype=np.float32).reshape(-1, 1)
    return dict(
        index=g5_data["index"], slot_row=g5_data["slot_row"], name_col=g5_data["name_col"],
        day=g5_data["day"], X=X, Y=y,
        folds=g5_data["folds"], n_features=X.shape[1], n_targets=1,
        n_obs=int(g5_data["n_obs"]), feature_names=fnames, target_names=["trend_ret_8"],
        payload_sha256=g5_data["payload_sha256"],
        cvext_payload_sha256=g5_data["cvext_payload_sha256"],
    )


def train_arm(data: dict, device: str) -> tuple[np.ndarray, np.ndarray, dict]:
    cfg = dict(cls="R2", model="xgb", tag="xgb_md6_lr03_n800", **CFG_XGB)
    axis = dict(name="trend_ret_8", target="trend_ret_8", kind="reg")
    oof, meta = g5t().score_axis(data, cfg, axis, device)
    torch.cuda.synchronize()
    S = g5t().build_g_matrix(oof, data["slot_row"], data["name_col"])
    G = g5t().cs_center(S)
    return G, oof, meta


def save_score(tag: str, G: np.ndarray, oof: np.ndarray, groups: tuple,
               meta: dict, gpu: dict, dfc: dict, n_feats: int) -> Path:
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    path = SCORES_DIR / f"{tag}.S.npz"
    prov = {"ticket": "T-20261231-L14", "arm": tag, "groups": list(groups),
            "n_feats": int(n_feats), "target": "trend_ret_8",
            "seed": SEED, "model": "xgb_md6_lr03_n800",
            "dfc_payload": dfc["payload_sha256"][:12],
            "grid": "g5-20261230 masked (g5 ⊂ df-c1), 1:1 books",
            "cs_center": "G[s,c]=pred−nanmean(pred,row)",
            "oof_folds": "1..7 cvext on g5 grid 2019..2025",
            "n_finite": int(np.isfinite(G).sum()),
            "oof_sha256": hashlib.sha256(
                np.asarray(oof, dtype=np.float64).tobytes()).hexdigest()[:16],
            "gpu": jsonable(gpu), "train_meta": jsonable(meta)}
    np.savez(path, G=np.asarray(G, dtype=np.float64),
             oof=np.asarray(oof, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))
    return path


def vol_sel_simple(G: np.ndarray, RV: np.ndarray) -> float | None:
    m = np.isfinite(G) & np.isfinite(RV)
    if m.sum() < 1000:
        return None
    a = np.abs(np.asarray(G, dtype=np.float64))[m]
    v = np.asarray(RV, dtype=np.float64)[m]
    return round(float(np.corrcoef(a, v)[0, 1]), 4)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-existing", action="store_true",
                    help="не переобучать руки, чьи .S.npz уже есть")
    a = ap.parse_args(argv)
    todo = ("C", "M") if a.smoke else tuple(ARMS)
    t0 = time.time()

    if not torch.cuda.is_available() and not a.skip_existing:
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")

    g5t().set_determinism()
    g5_data = g5t().load_dataset()
    panel_max = str(pd.Timestamp(max(pd.Timestamp(d) for d in g5_data["day"])).date())
    assert pd.Timestamp(panel_max) <= pd.Timestamp("2025-04-23"), f"панель > {panel_max}"
    assert not (g5_data["index"]["split"] == "test").any(), "test в датасете (запрещено)"
    n_test = 0

    print("loading df-c1 features on g5 grid ...", flush=True)
    dfc = load_dfc_on_g5_grid(g5_data)
    # sanity: скольким g5-строкам нашлись df-c1 фичи (должно быть 100 %)
    full = int(np.isfinite(dfc["X"]).sum(axis=1).size)
    print(f"g5 rows {g5_data['n_obs']} == dfc mapped {dfc['n_g5_obs']} == X rows "
          f"{dfc['X'].shape[0]} · features {dfc['X'].shape[1]} · panel {panel_max} · "
          f"n_test={n_test}", flush=True)

    # sanity: df-c1 rv_60 (raw) vs g5 rv_60 (adjusted) на общих клетках
    fmap_g5 = {n: i for i, n in enumerate(g5_data["feature_names"])}
    if "rv_60" in fmap_g5:
        g5_rv = np.asarray(g5_data["X"][:, fmap_g5["rv_60"]], dtype=np.float64)
        m = np.isfinite(g5_rv) & np.isfinite(dfc["rv60"])
        if m.sum() > 1000:
            cc = float(np.corrcoef(g5_rv[m], dfc["rv60"][m])[0, 1])
            print(f"[sanity] corr(g5.rv_60 adj, dfc.rv_60 raw) на {m.sum()} клетках = "
                  f"{cc:.4f}", flush=True)

    # corr(|G|, rv_60): источник — ADJUSTED rv_60 канон-инструмента (g5, ADR-0071),
    # консистентно с L13 (canon vol_sel = 0.4231); fallback — df-c1 raw.
    rv_src = "df-c1 (raw)"
    rv_vals = dfc["rv60"]
    if "rv_60" in fmap_g5:
        rv_vals = np.asarray(g5_data["X"][:, fmap_g5["rv_60"]], dtype=np.float64)
        rv_src = "g5 (adjusted, canon instrument)"
    RV = np.full((g5t().N_SLOTS, g5t().N_NAMES), np.nan, dtype=np.float64)
    fin = np.isfinite(rv_vals)
    RV[g5_data["slot_row"][fin], g5_data["name_col"][fin]] = rv_vals[fin]
    print(f"[rv] corr(|G|,rv_60) источник: {rv_src}", flush=True)

    gpu_before = _nvidia()
    scores: dict[str, Path] = {}
    train_meta: dict[str, dict] = {}
    _dfc_micro_n = sum(1 for grp in dfc["group_of"] if grp == "micro")
    n_arm_feats: dict[str, int] = {
        arm: (int(len(g5_data["feature_names"]) + _dfc_micro_n)
              if ARMS[arm].get("kind") == "canon_micro"
              else int(sum(1 for grp in dfc["group_of"] if grp in ARMS[arm]["groups"])))
        for arm in ARMS}
    for arm in todo:
        spec = ARMS[arm]
        tag = spec["tag"]
        p_existing = SCORES_DIR / f"{tag}.S.npz"
        if a.skip_existing and p_existing.is_file():
            scores[arm] = p_existing
            train_meta[arm] = dict(skip=True, n_feats=n_arm_feats[arm], n_finite=int(
                np.isfinite(np.load(p_existing)["G"]).sum()))
            print(f"... {tag}: skip-existing ({p_existing.name})", flush=True)
            continue
        tf = time.time()
        if spec.get("kind") == "canon_micro":
            d = canon_micro_dataset(g5_data, dfc)
            grp_label = "canon51+micro20"
        else:
            d = arm_dataset(g5_data, dfc, spec["groups"])
            grp_label = "+".join(spec["groups"])
        print(f"=== L14 train {arm} ({tag}: {grp_label} "
              f"n_feats={d['n_features']}) ...", flush=True)
        G, oof, meta = train_arm(d, "cuda:0")
        prov_groups = ("canon_micro",) if spec.get("kind") == "canon_micro" else spec["groups"]
        p = save_score(tag, G, oof, prov_groups, meta, gpu_before, dfc,
                       d["n_features"])
        scores[arm] = p
        train_meta[arm] = dict(elapsed_s=round(time.time() - tf, 1),
                               n_feats=n_arm_feats[arm], groups=grp_label,
                               n_finite=int(np.isfinite(G).sum()))
        print(f"... {tag}: n_finite {np.isfinite(G).sum()} · "
              f"{train_meta[arm]['elapsed_s']}с", flush=True)

    # --- оценка всех рук + канон-контроль ---
    ctx = gte().EvalContext()
    rows: dict[str, dict] = {}
    paths = {"canon": CANON_SCORE}
    for arm in todo:
        paths[arm] = scores[arm]
    for key, p in paths.items():
        print(f"[eval] {key} ...", flush=True)
        rows[key] = ctx.evaluate(p)

    vol_sel: dict[str, float | None] = {}
    for key, p in paths.items():
        Gp = ctx.gj.load_score_matrix(p, (ctx.panel.n, ctx.panel.m))
        vol_sel[key] = vol_sel_simple(Gp, RV)

    control = rows["canon"]
    c_mean, c_rw = control["stats"]["mean_pct"], control["stats"]["r_w_bp"]
    c_ic24 = gte().ic_all(control, 24)
    c_ic8 = gte().ic_all(control, 8)
    print(f"[control canon] mean {c_mean} · r_w {c_rw} · IC8 {c_ic8} · IC24 {c_ic24} · "
          f"vol_sel {vol_sel['canon']}", flush=True)

    verdicts: dict[str, dict] = {}
    for arm in todo:
        r = rows[arm]
        s = r["stats"]
        ic24 = gte().ic_all(r, 24)
        v = dict(
            mean=round(float(s["mean_pct"]), 4) if s["mean_pct"] is not None else None,
            r_w=round(float(s["r_w_bp"]), 3) if s["r_w_bp"] is not None else None,
            ic8=gte().ic_all(r, 8), ic24=ic24,
            dmean=round(float(s["mean_pct"]) - c_mean, 4) if s["mean_pct"] is not None else None,
            mean_ge_c=bool(s["mean_pct"] is not None and s["mean_pct"] >= N1["mean"]),
            ic24_ge_c=bool(ic24 is not None and ic24 >= N1["ic24"]),
            rw_ge_c=bool(s["r_w_bp"] is not None and s["r_w_bp"] >= N1["r_w"]),
            confirmed=bool(arm != "C" and s["mean_pct"] is not None
                           and s["mean_pct"] >= N1["mean"]
                           and ic24 is not None and ic24 >= N1["ic24"]
                           and s["r_w_bp"] is not None and s["r_w_bp"] >= N1["r_w"]),
        )
        verdicts[arm] = v
        if arm == "C":
            v["note"] = "контроль-субстрат (raw base62), исключён из CONFIRMED, как в L13"
        print(f"[{arm}] mean {s['mean_pct']} · r_w {s['r_w_bp']} · IC8 {v['ic8']} · "
              f"IC24 {v['ic24']} · confirmed {v['confirmed']}", flush=True)

    # CONFIRMED вычисляется только для рук-гипотез HYP_ARMS (C — субстрат-контроль).
    hyp_arms = [a for a in todo if a in HYP_ARMS]
    confirmed_any = any(verdicts[a]["confirmed"] for a in hyp_arms)
    print(f"CONFIRMED_ANY (руки-гипотезы {hyp_arms}, контроль C исключён) = "
          f"{confirmed_any}", flush=True)
    candidate = False  # ворота N5 (mean ≥3.0) — только на повторе N5
    out = dict(
        ticket="T-20261231-L14", wave="L14", phase="df-c1-micro-on-canonical-instrument",
        dfc_payload=dfc["payload_sha256"][:12], model="xgb_md6_lr03_n800",
        seed=SEED, n_test=0, panel_max=panel_max,
        grid="g5 masked (g5 ⊂ df-c1, 1 197 705, 1:1 books)",
        gate=dict(mean_ge_0927=True, ic24_ge_001886=True, rw_ge_3641=True),
        control=dict(mean=c_mean, r_w=c_rw, ic8=c_ic8, ic24=c_ic24,
                     n=int(control["stats"]["n"]), T=control["stats"]["turnover_T_Nav_per_month"],
                     vol_sel=vol_sel["canon"]),
        sanity_dfc_rows=dfc["n_g5_obs"], n_dfc_obs=dfc["n_dfc_obs"],
        rows={k: dict(stats=rows[k]["stats"], by_year={
                str(y): {kk: vv for kk, vv in d.items()}
                for y, d in rows[k]["by_year"].items()},
            epoch=rows[k]["epoch"], ic8=rows[k]["ic8"], ic24=rows[k]["ic24"],
            top1=dict(rw_2024=rows[k]["top1"]["rw_2024"],
                      rw_2025=rows[k]["top1"]["rw_2025"])) for k in rows},
        train_meta=train_meta, vol_sel=vol_sel, verdicts=verdicts,
        confirmed_any=confirmed_any, candidate=candidate,
        confirmed_note="руки-гипотезы M/X/F/A; контроль C (субстрат base62-raw) исключён",
        gpu=gpu_before, git=git_rev(), smoke=bool(a.smoke),
        elapsed_s=round(time.time() - t0, 1),
    )

    json_path = Path(str(REPORT) + ".json")
    json_path.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=1,
                                    default=str), encoding="utf-8")

    # -------- markdown --------
    L: list[str] = []
    A = L.append
    A("# L14 — df-c1 микроструктура (20 фич) на канон-инструменте (T-20261231-L14)")
    A("")
    A(f"- Субстрат: frozen `df-c1-20261225` (payload {dfc['payload_sha256'][:12]}…) · "
      f"{dfc['X'].shape[1]} фичи · 1 197 785 obs, **замаскирован на канон-грид g5** "
      f"(g5 ⊂ df-c1, → 1 197 705, 1:1 книги). Таргет канон `trend_ret_8` (adjusted), фолды "
      f"`g5-20261230-cvext` 1..7, панель ≤ {panel_max}, n_test=0. Модель `xgb_md6_lr03_n800` (CUDA). "
      f"Судья v6 канон N5 (k4/H24/dec .65/floor −2%/guards/TP=4SL/rank_gate, cost 7.25).")
    A(f"- git `{out['git']}` · seed {SEED} · GPU `{out['gpu'].get('name')}` · "
      f"{out['elapsed_s']}s.")
    A("")
    A("## 1. Контроль (canon)")
    A(f"**canon `{CANON_SCORE.stem}`:** mean {c_mean} · r_w {c_rw} · n "
      f"{control['stats']['n']} · T {control['stats']['turnover_T_Nav_per_month']} · "
      f"IC8 {c_ic8} · IC24 {c_ic24} · corr(|G|,rv) {vol_sel['canon']}.")
    A("")
    A("## 2. Руки (фичи df-c1)")
    A("| arm | groups | n_feats | mean %/мес | Δmean | r_w бп | IC8 | IC24 | maxDD | n | T | "
      "corr|G|,rv | mean≥C | IC24≥C | r_w≥C | CONFIRMED |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|:-:|:-:|:-:|")
    for arm in todo:
        r = rows[arm]
        s = r["stats"]
        v = verdicts[arm]
        A(f"| {arm} (`{ARMS[arm]['tag']}`) | "
          f"{train_meta[arm].get('groups') or '+'.join(ARMS[arm].get('groups', ()))} | "
          f"{train_meta[arm].get('n_feats', n_arm_feats[arm])} | {s['mean_pct']} | "
          f"{v['dmean']} | {s['r_w_bp']} | {v['ic8']} | {v['ic24']} | "
          f"{s['maxDD']} | {s['n']} | {s['turnover_T_Nav_per_month']} | "
          f"{vol_sel.get(arm, '—')} | {'✓' if v['mean_ge_c'] else '✗'} | "
          f"{'✓' if v['ic24_ge_c'] else '✗'} | {'✓' if v['rw_ge_c'] else '✗'} | "
          f"{'**ДА**' if v['confirmed'] else '—'} |")
    A("")
    A("## 3. Эпохи 2019–23 vs 2024–25 (распад)")
    A("| arm | mean 2019–23 | r_w 2019–23 | IC24 2019–23 | mean 2024–25 | r_w 2024–25 | IC24 2024–25 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for key in ("canon",) + todo:
        eb = rows[key]["epoch"]
        e, t = eb["early_2019_2023"], eb["late_2024_2025"]
        A(f"| {key} | {e['mean_pct']} | {e['r_w_bp']} | {e['ic_h24_mean']} | "
          f"{t['mean_pct']} | {t['r_w_bp']} | {t['ic_h24_mean']} |")
    A("")
    A("## 4. By-year (7 лет, mean %/мес)")
    A("| arm | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in ("canon",) + todo:
        by = rows[key]["by_year"]
        A(f"| {key} | " + " | ".join(
            str(by.get(str(y), {}).get("mean_pct", "—")) for y in range(2019, 2026)) + " |")
    A("")
    A("## 5. Вердикт")
    for arm in todo:
        v = verdicts[arm]
        A(f"- **{arm}:** mean≥C {'✓' if v['mean_ge_c'] else '✗'} (Δ{v['dmean']}) · "
          f"IC24≥C {'✓' if v['ic24_ge_c'] else '✗'} · r_w≥C {'✓' if v['rw_ge_c'] else '✗'} · "
          f"**CONFIRMED = {'ДА' if v['confirmed'] else 'НЕТ'}**"
          f"{' — ' + v['note'] if v.get('note') else ''}")
    A("")
    A(f"**CONFIRMED_ANY (руки-гипотезы M/X/F/A; контроль C — только диагностика субстрата, "
      f"исключён, как в L13) = {'ДА' if confirmed_any else 'НЕТ'}** · CANDIDATE = НЕТ (ворота "
      f"N5 mean≥3.0 — только на повторе N5) · {out['elapsed_s']}s")
    A("")
    A("`test` не читался (n_test=0); df-c1 фичи frozen (pre-ADR-0071, raw-price-based); книга — на "
      "dividend-adjusted канон-инструменте; при FAIL — новый рычаг/контур (ADR-0085); живая торговля "
      "запрещена (G7/G8).")
    A("")
    Path(str(REPORT) + ".md").write_text("\n".join(L), encoding="utf-8")
    print(f"-> {json_path} · confirmed_any={confirmed_any} · candidate={candidate} · "
          f"{out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
