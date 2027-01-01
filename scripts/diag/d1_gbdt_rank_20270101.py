r"""D1 (PLAN-20270101 «FULL-STACK», ADR-0094 → D1) — GBDT-rank на базе G1.

Пре-рег: T-20270101-D1 (docs/experiments/TRIALS.md, аддитив ДО кода).

Цель D1 (диагностика, не кандидат, n_test=0): на уже отобранных в B2/ADR-0094 90
фичах G1 (канон-51 + g6-1m-36 + спред-3) заменить регрессионный GBDT руки G1
(xgb_md6_lr03_n800 на ``trend_ret_8``) на GBDT с РАНГОВЫМ объективом
(``rank:pairwise``, query = слот, relevance = per-slot ``rank_pct_h24``) — выжать
из той же информации больше IC (та же инфа, лучше извлечённая).

Судья (формула пре-рега T-20270101-D1):
  * парная ΔIC24  D1-скор vs G1-скор  (та же панель B1, те же слоты, пары по
    слотам: t > 1.65 И одностор. 95 % lower-bound > 0 — b2fg.paired_by_year) И
    по-годово ≥ 5/7 лет с IC-ростом;
  * ΔEV-книга судьи v6 (k4/H24, frozen HP) — справка: D1 vs G1 (mean %/мес,
    r_w, n; improves/worsens).

Реализация — реюз проверенных B2-функций (сборка панели/фолдов/фич, ic_vector,
paired_by_year, build_g_matrix_b1, cs_center, b2_book.book) с изменением только
объектива (rank) и цели (rank_pct_h24). Критичный фикс B2 (патч
``surge_judge_v6.VAL_END = 2025-12-02``) уже в b2_book.book — ловушка известна,
тест не читается (аудит n_test=0 в book + assert панели ≤ VAL_END_B1).

Инварианты: панель B1 ≤ 2025-12-02; сплит train/val по конвенции ADR-0090
(purge/embargo 8/24, TRAIN_END 2025-12-02, fold 1..7 OOF); все оценки
dividend-adjusted (ADR-0071); `test` не читается (n_test=0); ворота/риск-лимиты
не меняются. GPU обязателен (XGBoost device=cuda, RULES §6 fail-fast).
5 сидов (SEED+0..4) → ансамбль OOF + разброс (медиана/мин-макс ΔIC)

Запуск:
    .\scripts\run.ps1 scripts\diag\d1_gbdt_rank_20270101.py            (полный)
    .\scripts\run.ps1 scripts\diag\d1_gbdt_rank_20270101.py --only-data (без GPU)
"""
from __future__ import annotations

import argparse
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
import b2_book_20270101 as b2book                    # noqa: E402  (book(), build_p_ctx(), by_year())
import b2_feature_groups_20270101 as b2fg            # noqa: E402  (ensure_panel/build_cv/ic_vector/paired_by_year/...)
import g5_dataset_20261230 as g5d                    # noqa: E402
import g5_target_train_20261230 as g5t                # noqa: E402  (score_axis, cs_center)
from nn_robot.data import hg_d0_stats as d0s         # noqa: E402  (forward_own_returns)
from nn_robot.data import hg_d2_features as d2f      # noqa: E402  (_slot_pct_rank)


SEED = 20270101
TICKET = "T-20270101-D1"
CACHE = ROOT / ".tmp" / "d1-20270101"
B2_CACHE = ROOT / ".tmp" / "b2-20270101"
REPORT_STEM = ROOT / "reports" / "d1-gbdt-rank-20270101"
H = 24
WARMUP = b2fg.WARMUP_SLOTS            # 60
CFG = dict(b2fg.CFG)                  # frozen xgb_md6_lr03_n800
AXIS = dict(name="rank_pct_h24", target="rank_pct_h24", kind="rank")


def git_rev() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only-data", action="store_true",
                    help="построить/закэшировать X90 + Y_rank без GPU")
    ap.add_argument("--seeds", type=int, default=5, help="число сидов rank-GBDT")
    ap.add_argument("--seed-start", type=int, default=SEED, help="первый seed")
    a = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    # ---------------- данные (CPU, реюз B2) -----------------------------------
    pr = b2fg.ensure_panel()
    panel = pr["panel_adj"]
    n_slots, n_names = int(panel.n), int(panel.m)
    df, slot_arr, col_arr, data_folds = b2fg.build_cv(panel)
    n_obs = int(len(df))
    slot_row = df["slot_row"].to_numpy(dtype=np.int64)
    print(f"[d1-data] n_obs={n_obs} n_slots={n_slots} n_names={n_names}", flush=True)
    assert pd.Timestamp(df["day"].max()) <= b1.VAL_END_B1, "index после val_end (test!)"
    assert pd.Timestamp(max(panel.slot_day)) <= b1.VAL_END_B1
    slot_year = np.array([int(pd.Timestamp(d).year) for d in panel.slot_day],
                         dtype=np.int64)

    # X = 90 фич G1: канон-51 + g6-1m-36 + спред-3 (B2-кэши; B2:G1 arm>bit-в-bит база)
    x_path = CACHE / "x90.f32.npy"
    if a.only_data or not x_path.exists():
        canon_feats = g5d.build_feature_arrays(panel, pr["vol"])
        X_base = np.column_stack(
            [b2fg.flatten(canon_feats[f], slot_arr, col_arr) for f in g5d.FEATURE_NAMES])
        # B2-кэши g1/spread уже на диске (b2_feature_groups main, полный прогон)
        X1 = np.asarray(np.load(B2_CACHE / "g1_rows.f32.npy", mmap_mode="r"),
                        dtype=np.float64)
        Xsp = np.asarray(np.load(B2_CACHE / "spread.f32.npy", mmap_mode="r"),
                         dtype=np.float64)
        assert X1.shape[0] == n_obs and Xsp.shape[0] == n_obs, "B2-кэш фич не совпал по строкам"
        X = np.column_stack([X_base, X1, Xsp]).astype(np.float32)
        print(f"[d1-feat] X90 shape={X.shape} n_nan={int(np.isnan(X).sum())}", flush=True)
        np.save(x_path, X)
    else:
        X = np.asarray(np.load(x_path, mmap_mode="r"), dtype=np.float32)

    # y = per-slot rank_pct_h24 (net, аддитив канона g5: rank_pct_* над net-return).
    # Внутри слота константная RT-издержка не меняет ранги (эквивалент gross) — явно.
    y_path = CACHE / "y_rank.f32.npy"
    fwd_path = CACHE / "fwd24.f32.npy"
    C = np.asarray(panel.close, dtype=np.float64)
    fwd = d0s.forward_own_returns(C, H)                      # IC-базис (gross, как B2)
    np.save(fwd_path, fwd.astype(np.float32))
    if a.only_data or not y_path.exists():
        rank = d2f._slot_pct_rank(fwd - g5d.COST_BP_RT / 1e4)
        Y = b2fg.flatten(rank, slot_arr, col_arr).reshape(-1, 1).astype(np.float32)
        print(f"[d1-y] rank_pct_h24 shape={Y.shape} "
              f"finite={int(np.isfinite(Y).sum())}/{n_obs} "
              f"min={float(np.nanmin(Y)):.3f} max={float(np.nanmax(Y)):.3f}", flush=True)
        np.save(y_path, Y)

    if a.only_data:
        print(json.dumps({"mode": "only-data", "x90": str(x_path),
                          "y": str(y_path), "fwd24": str(fwd_path),
                          "n_test_read": 0, "elapsed_s": round(time.time() - t0, 1)},
                         ensure_ascii=False))
        return 0

    Y = np.asarray(np.load(y_path, mmap_mode="r"), dtype=np.float32)

    # ---------------- GPU -----------------------------------------------
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")
    device = "cuda:0"
    b2fg.set_determinism()

    data = {"X": np.asarray(X, dtype=np.float32),
            "Y": np.asarray(Y, dtype=np.float32),
            "n_obs": n_obs, "folds": data_folds, "slot_row": slot_row,
            "target_names": [AXIS["target"]]}

    gpu0 = g5t.nvidia_smi() if hasattr(g5t, "nvidia_smi") else {}
    print(f"[d1-train] CFG={CFG['tag']} axis={AXIS['name']} n_seeds={a.seeds} "
          f"gpu={gpu0.get('name', '?')}", flush=True)

    oofs: list[np.ndarray] = []
    ics: list[np.ndarray] = []
    meta_last = None
    for i in range(a.seeds):
        g5t.SEED = a.seed_start + i            # single-source seed XGBoost (идем g5t.SEED)
        oof, meta = g5t.score_axis(data, CFG, AXIS, device)
        np.save(CACHE / f"oof_seed{i}.f32.npy", oof.astype(np.float32))
        Gs = g5t.cs_center(b2fg.build_g_matrix_b1(oof, slot_row, col_arr,
                                                  n_slots, n_names))
        np.savez(CACHE / f"g_seed{i}.npz", G=Gs)
        ic, _ok = b2fg.ic_vector(Gs, fwd, WARMUP)
        oofs.append(np.asarray(oof, dtype=np.float64))
        ics.append(ic)
        meta_last = meta
        torch.cuda.empty_cache()
        print(f"[d1-seed {a.seed_start+i}] IC24_seed={np.nanmean(ic[_ok]):.4f} "
              f"n_best={meta['n_best']} time={meta['elapsed_s']}s", flush=True)

    mean_oof = np.mean(oofs, axis=0)
    G_D1 = g5t.cs_center(b2fg.build_g_matrix_b1(mean_oof, slot_row, col_arr,
                                                n_slots, n_names))
    np.savez(CACHE / "g_D1.npz", G=G_D1)

    # ---------------- референс: G1/B2 + самопроверка IC -----------------------
    G_base = np.asarray(np.load(B2_CACHE / "g_baseline.npz")["G"], dtype=np.float64)
    G_G1 = np.asarray(np.load(B2_CACHE / "g_G1.npz")["G"], dtype=np.float64)
    assert G_base.shape == G_G1.shape == G_D1.shape == (n_slots, n_names)
    ic_base, _ob = b2fg.ic_vector(G_base, fwd, WARMUP)
    ic_g1, _o1 = b2fg.ic_vector(G_G1, fwd, WARMUP)
    ic_d1, _od = b2fg.ic_vector(G_D1, fwd, WARMUP)
    san = {"ic_base_all": round(float(np.nanmean(ic_base[_ob])), 4),
           "ic_g1_all": round(float(np.nanmean(ic_g1[_o1])), 4),
           "ic_d1_all": round(float(np.nanmean(ic_d1[_od])), 4)}
    print(f"[d1-sanity] B2-референс IC24: base={san['ic_base_all']} (ожид .0246) "
          f"G1={san['ic_g1_all']} (ожид .0362) · D1={san['ic_d1_all']}", flush=True)

    # ---------------- парная ΔIC24: D1 vs G1 ---------------------------------
    paired = b2fg.paired_by_year(ic_g1, ic_d1, slot_year)
    n_pos_years = int(sum(1 for y, r in paired["by_year"].items()
                          if r.get("d_mean") is not None and r["d_mean"] > 0))
    n_years = int(len(paired["by_year"]))
    gate = bool(paired["all"].get("pass_gate", False) and n_pos_years >= 5)

    seed_stats = []
    for i, ic_i in enumerate(ics):
        pa_i = b2fg.paired_by_year(ic_g1, ic_i, slot_year)
        seed_stats.append({"seed": a.seed_start + i,
                           "ic24": pa_i["all"].get("ic_arm"),
                           "d_ic": pa_i["all"].get("d_mean"),
                           "t": pa_i["all"].get("t"),
                           "gate": pa_i["all"].get("pass_gate")})
    d_all = [s["d_ic"] for s in seed_stats if s["d_ic"] is not None]
    seed_sum = {"median_d": round(float(np.median(d_all)), 4),
                "min_d": round(float(np.min(d_all)), 4),
                "max_d": round(float(np.max(d_all)), 4),
                "n": len(d_all)}

    # ---------------- ΔEV-книга судьи v6: D1 vs G1 (справка) -------------------
    from nn_robot.signal.surge_judge_v6 import judge_hh_v6 as judge  # noqa: E402
    p_ctx = b2book.build_p_ctx()
    st_g1, res_g1, _ = b2book.book(p_ctx, judge, G_G1, k=4, H=H, guards=True, dec=0.65)
    st_d1, res_d1, _ = b2book.book(p_ctx, judge, G_D1, k=4, H=H, guards=True, dec=0.65)
    assert st_g1["n_test"] == 0 and st_d1["n_test"] == 0, "n_test != 0"
    by_g1 = b2book.by_year(res_g1, p_ctx["sh_adj"])
    by_d1 = b2book.by_year(res_d1, p_ctx["sh_adj"])
    book_rows = {
        "G1(reg)": {"ic24": san["ic_g1_all"],
                    "mean_pct": st_g1["mean_pct"], "r_w_bp": st_g1["r_w_bp"],
                    "n": int(st_g1["n"]), "T": st_g1["turnover_T_Nav_per_month"],
                    "cost": st_g1["cost"], "maxDD": st_g1["maxDD"],
                    "p5": st_g1["p5"], "worst": st_g1["worst"]},
        "D1(rank)": {"ic24": san["ic_d1_all"],
                     "mean_pct": st_d1["mean_pct"], "r_w_bp": st_d1["r_w_bp"],
                     "n": int(st_d1["n"]), "T": st_d1["turnover_T_Nav_per_month"],
                     "cost": st_d1["cost"], "maxDD": st_d1["maxDD"],
                     "p5": st_d1["p5"], "worst": st_d1["worst"]},
    }
    de = {"d_mean_pct": round(float(st_d1["mean_pct"] - st_g1["mean_pct"]), 4),
          "d_rw": round(float(st_d1["r_w_bp"] - st_g1["r_w_bp"]), 2),
          "d_n": int(st_d1["n"] - st_g1["n"]),
          "direction": ("improves" if st_d1["mean_pct"] > st_g1["mean_pct"]
                        else "worsens")}
    print(f"[d1-book] G1: {st_g1['mean_pct']} %/мес · r_w {st_g1['r_w_bp']} бп · "
          f"n {st_g1['n']} · T {st_g1['turnover_T_Nav_per_month']} (ожид .643/30.83)",
          flush=True)
    print(f"[d1-book] D1: {st_d1['mean_pct']} %/мес · r_w {st_d1['r_w_bp']} бп · "
          f"n {st_d1['n']} · T {st_d1['turnover_T_Nav_per_month']} · "
          f"Δ mean {de['d_mean_pct']:+.3f} · Δ r_w {de['d_rw']:+.2f} · {de['direction']}",
          flush=True)

    # ---------------- отчёт --------------------------------------------------
    out = {
        "ticket": TICKET, "step": "D1", "n_test_read": 0,
        "panel": {"n_slots": n_slots, "n_names": n_names,
                  "val_end": str(b1.VAL_END_B1.date())},
        "model": {"kind": "xgb_rank_pairwise", "cfg": CFG["tag"],
                  "axis": AXIS["name"], "n_feat": int(X.shape[1]),
                  "n_seeds": a.seeds, "seed_start": a.seed_start,
                  "seeds": [s["seed"] for s in seed_stats]},
        "sanity": san,
        "paired_dIC24_D1_vs_G1": paired,
        "gate": {"verdict": bool(gate), "required": "t>1.65 & ci_lo>0 & >=5/7 yr",
                 "t": paired["all"].get("t"),
                 "ci_lo_1s": paired["all"].get("ci", {}).get("lo"),
                 "n_pos_years": n_pos_years, "n_years": n_years,
                 "seed_dispersion": seed_sum,
                 "seeds": seed_stats},
        "book": {"policy": dict(b2book.CFG, cost_bp_side=b2book.COST_BP_SIDE,
                                risk_cap_nav=True, cash_break=True, rank_gate=True,
                                signed=True, liq=True),
                 "VAL_END_patch": "surge_judge_v6.VAL_END -> 2025-12-02 (n_test=0 audit)",
                 "rows": book_rows, "de": de,
                 "by_year": {"G1": {str(y): by_g1[str(y)] for y in range(2019, 2026)
                                    if str(y) in by_g1},
                             "D1": {str(y): by_d1[str(y)] for y in range(2019, 2026)
                                    if str(y) in by_d1}}},
        "runtime": {"git_sha": git_rev(), "seed": a.seed_start,
                    "gpu_name": gpu0.get("name", "?"),
                    "total_elapsed_s": round(time.time() - t0, 1)},
    }
    REPORT_STEM.parent.mkdir(parents=True, exist_ok=True)
    REPORT_STEM.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    REPORT_STEM.with_suffix(".md").write_text(render_md(out), encoding="utf-8")
    print(json.dumps({"report": str(REPORT_STEM) + ".json", "n_test_read": 0,
                      "gate": gate, "de": de, "sanity": san,
                      "elapsed_s": out["runtime"]["total_elapsed_s"]},
                     ensure_ascii=False, indent=1))
    return 0


def render_md(out: dict) -> str:
    pair = out["paired_dIC24_D1_vs_G1"]["all"]
    ci = pair.get("ci", {})
    p_years = out["gate"]["n_pos_years"]
    by = out["paired_dIC24_D1_vs_G1"]["by_year"]
    yr = " ".join(f"{y}:{r['d_mean']}" for y, r in sorted(by.items()))
    bk = out["book"]
    rows = bk["rows"]
    de = bk["de"]
    L = [
        f"# D1 — GBDT-rank на базе G1 (PLAN-20270101, {out['ticket']}, n_test=0)",
        "",
        f"- Панель **B1**: {out['panel']['n_slots']} слотов × {out['panel']['n_names']} имён, "
        f"≤ {out['panel']['val_end']} (adjusted, G3-маска, soft-247).",
        f"- Модель: XGBoost `rank:pairwise` (query=слот), relevance = per-slot "
        f"`rank_pct_h24` · {out['model']['n_feat']} фич G1 (канон-51+g6-36+спред-3) · "
        f"{out['model']['n_seeds']} сидов (ансамбль OOF) · CFG {out['model']['cfg']}.",
        "",
        "### Самопроверка базы (B2-референс IC24)",
        f"baseline {out['sanity']['ic_base_all']} (ожид .0246) · G1 {out['sanity']['ic_g1_all']} "
        f"(ожид .0362) · D1 {out['sanity']['ic_d1_all']}.",
        "",
        "### Ворота 1 — парная ΔIC24: D1 vs G1 (гейт: t>1.65 & одностор. 95% lo>0 & ≥5/7 лет)",
        f"ΔIC24 ALL **{pair.get('d_mean')}** (IC {pair.get('ic_base')}→{pair.get('ic_arm')}) · "
        f"t **{pair.get('t')}** · одностор. lo={ci.get('lo')} · "
        f"позитивных лет **{p_years}/{out['gate']['n_years']}** · "
        f"boot-years CI {pair.get('boot_years', {}).get('ci')} · "
        f"**гейт: {'PASS' if out['gate']['verdict'] else 'FAIL'}**",
        f"- Разброс по сидам: ΔIC медиана {out['gate']['seed_dispersion']['median_d']} "
        f"(мин {out['gate']['seed_dispersion']['min_d']} / макс "
        f"{out['gate']['seed_dispersion']['max_d']}).",
        f"- по-годовая ΔIC: {yr}",
        "",
        "### Ворота 2 — ΔEV-книга судьи v6 (справка; k4/H24, frozen HP)",
        "| рука | IC24 | mean %/мес | r_w бп | n | T | cost %/мес | maxDD | p5 | worst |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ("G1(reg)", "D1(rank)"):
        r = rows[tag]
        L.append(f"| {tag} | {r['ic24']} | {r['mean_pct']} | {r['r_w_bp']} | {r['n']} | "
                 f"{r['T']} | {r['cost']} | {r['maxDD']} | {r['p5']} | {r['worst']} |")
    L += [
        "",
        f"- Δ mean **{de['d_mean_pct']:+.3f} %/мес** · Δ r_w **{de['d_rw']:+.2f} бп** · "
        f"Δ n {de['d_n']:+d} · книга **{de['direction']}** · n_test=0 обе руки.",
        "",
        "## Вердикт D1 (диагностика)",
        "- Пре-рег T-20270101-D1: D1-скор с ΔIC24 CI>0 и/или улучшение книги относительно "
        "G1 — база для D2; если D1 ≤ G1 по обоим метрам — 1m-путь исчерпан на GBDT, "
        "маршрут к D2 (кастомная модель) — тоже число, не стоп.",
        f"- `test` не читался (n_test=0); ворота/риск-лимиты/сплит не менялись.",
        "",
        "## Runtime",
        f"- git sha `{out['runtime']['git_sha']}` · seed {out['runtime']['seed']} · "
        f"GPU {out['runtime']['gpu_name']} · elapsed {out['runtime']['total_elapsed_s']}s",
        "- Политика книги: " + json.dumps(bk["policy"], ensure_ascii=False),
        f"- патч VAL_END: {bk['VAL_END_patch']}",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
