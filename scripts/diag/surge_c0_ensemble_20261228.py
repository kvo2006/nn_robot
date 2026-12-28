"""C0 — L2-ансамбль готовых направленных OOF-скоров G_B1 + G_gbdt70 + G_n1 (T-20261228-109/C0).

Пре-рег: AMEND-C0 в `docs/experiments/TRIALS.md` (после ИТОГ B1). Объект — один вопрос:
улучшает ли декоррелированный ансамбль (|rank-corr| <= 0.70, равный ранк-средний по слотам,
MAPLE) книгу против лучшего компонента настолько, что проходят ворота C0.

Компоненты (frozen/read-only, OOF float64 (20087, 153), finite 1 117 419):
  1. G_B1     — reports/surge-b1-book-train-20261228.S.npz (key G; XGBRanker на Y_book, EXP-009)
  2. G_gbdt70 — reports/surge-cand3-gbdt70.S.npz (key G; frozen gbdt70 из p2)
  3. G_n1     — reports/surge-p2-20261225-real-b.S.npz (key n1; frozen база-ранкер n1)

Этапы (пре-рег):
  A. Нормализация: r_c = sign(G_c) * per-slot pct-rank(|G_c|) (направленность сохраняется).
  B. Декорреляция (train-only): Spearman |rank-corr| на ячейках (is_train ∧ M_BOTH ∧ все 3
     конечны); обход фиксирован ORDER=(gbdt70 -> n1 -> B1); включаем, если |rank-corr| с каждым
     уже включённым <= 0.70. Итог — подмножество S (1..3).
  C. G_ens[s,n] = mean(rank_pct[c,s,n] for c in S), где все c in S конечны, иначе NaN.
  D. save reports/surge-c0-ensemble.S.npz (key G + provenance).
  E. Книги компонентов (--components): frozen-батарея на каждом score-файле (референс mean
     для ворот «mean > max»).
  F. Книга ансамбля: frozen-батарея на G_ens. Канон==RERUN байт-в-байт (payload + G-матрица).

Ворота C0 (pre-reg; test не читается, ADR-0044):
  mean_ens > max(mean компонентов)
  ∧ Δ CI LB > 0  (Δ = mean_ens − mean_maxcomp; month-block bootstrap B=2000, seed 20261228,
    q=0.05 на попарной разнице месяц-серий deployment-книг, реконструируемых помощниками батареи)
  ∧ PBO <= 0.2  ∧  placebo_n >= 100  ∧  cost_drag <= 0.27.
Gate-блоки frozen-батареи (gate_mean>=3.0 и т.д.) отчитываются как есть, но воротный вердикт
C0 — по пунктам выше (ансамбль — малый кирпич, цель — улучшение над компонентом + CI).

Производительность: CPU-джоб, обоснование RULES §6 — frozen-батарея (судья v5) это numpy-rollout,
не обучаемая на GPU часть; сами скоры компонентов уже обучены на GPU в предыдущих шагах
(EXP-005/009). Пул n_workers=8.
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

import surge_cand2_accept_20261228 as b                # noqa: E402  (замороженная батарея T-104)
import surge_a1_accept_20261227 as a1                  # noqa: E402

DEF_OUT = ROOT / "reports/surge-c0-ensemble-20261228"
G_B1_NPZ = ROOT / "reports/surge-b1-book-train-20261228.S.npz"
G_GBDT_NPZ = ROOT / "reports/surge-cand3-gbdt70.S.npz"
G_N1_NPZ = ROOT / "reports/surge-p2-20261225-real-b.S.npz"

SHAPE = (20087, 153)
CORR_MAX = 0.70                                        # |rank-corr| порог MAPLE
ORDER = ("gbdt70", "n1", "B1")                         # фиксированный обход декорреляции
CI_SEED = 20261228
CI_B = 2000
CI_Q = 0.05
GATE_PBO = 0.2
GATE_COST = 0.27
GATE_PLACEBO_N = 100

_SHA_SKIP = ("elapsed_s", "generated_utc", "payload_sha256", "score_npz", "rerun")


def _sha_obj(obj):
    """Рекурсивно убирает недетерминированные поля (как B1)."""
    if isinstance(obj, dict):
        return {k: _sha_obj(v) for k, v in obj.items() if k not in _SHA_SKIP}
    if isinstance(obj, list):
        return [_sha_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sha_obj(v) for v in obj]
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    return obj


def payload_sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(_sha_obj(obj), sort_keys=True,
                                     ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


def load_component(key_order: tuple) -> dict:
    """Загрузить компоненты: (метка -> матрица float64 (20087,153)). Ключи npz: B1/G, gbdt70/G, n1/n1."""
    loc = {
        "B1": (G_B1_NPZ, "G"),
        "gbdt70": (G_GBDT_NPZ, "G"),
        "n1": (G_N1_NPZ, "n1"),
    }
    comp = {}
    for lab in key_order:
        p, k = loc[lab]
        with np.load(p) as z:
            G = np.asarray(z[k], dtype=np.float64)
        if G.shape != SHAPE:
            raise ValueError(f"{lab}: shape {G.shape} != {SHAPE}")
        n_fin = int(np.isfinite(G).sum())
        if n_fin != 1_117_419:
            raise ValueError(f"{lab}: finite {n_fin} != 1_117_419 (ожидается, как в батче)")
        comp[lab] = G
    return comp


def per_slot_rank_pct(G: np.ndarray) -> np.ndarray:
    """per-slot pct-rank ячеек матрицы (n_slots, n_names): группа = слот (row).

    Метод average-тиев (pandas groupby rank pct=True), монотонно 0..1 внутри слота,
    NaN->NaN (ранжирование только по конечным ячейкам слота). Идентичен B1-семантике
    («per-slot pct-rank по строкам панели»), но для матричной формы.
    """
    fin = np.isfinite(G)
    out = np.full(G.shape, np.nan)
    if not fin.any():
        return out
    rows, cols = np.nonzero(fin)
    df = pd.DataFrame({"slot": rows, "v": G[rows, cols].astype(np.float64)})
    pct = df.groupby("slot")["v"].rank(pct=True, method="average").to_numpy()
    out[rows, cols] = pct
    return out


def signed_rank_component(G: np.ndarray) -> np.ndarray:
    """r_c[s,n] = sign(G[s,n]) * per_slot_pct_rank(|G|)[s,n] ∈ (-1, 1).

    Направленность обязательна: судья v5 берёт sign(G) = направление, |G| = конвикшен.
    pct-rank магнитуды внутри слота (0..1), знак исходного направленного скора.
    """
    rmag = per_slot_rank_pct(np.abs(G))
    sgn = np.sign(G)
    sgn = np.where(np.isnan(rmag), np.nan, np.where(sgn == 0, 1.0, sgn))
    return rmag * sgn


def combos(labels: tuple) -> list:
    return [(labels[i], labels[j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]


def _pair_key(a: str, b: str) -> str:
    """Каноничный ключ пары по фиксированному порядку ORDER (не по строкам!)."""
    i, j = c0pos(a), c0pos(b)
    if i > j:
        i, j = j, i
    return f"{ORDER[i]}~{ORDER[j]}"


def c0pos(lab: str) -> int:
    return ORDER.index(lab)


def rank_corr_train_only(r: dict, sh: dict) -> dict:
    """Попарный Spearman |rank-corr| на train-ячейках (is_train ∧ M_BOTH ∧ все 3 конечны).

    M_BOTH/is_train — пер-слотовые (n,) маски (как в батарее); разворачиваем на ячейки
    через [:, None] (внутри слота все имена).
    """
    is_train = np.asarray(sh["is_train"], dtype=bool)
    ms_slot = np.asarray(sh["M_BOTH"], dtype=bool) & is_train
    fin = (np.isfinite(r["B1"]) & np.isfinite(r["gbdt70"]) & np.isfinite(r["n1"]))
    cells = ms_slot[:, None] & fin
    n_cells = int(cells.sum())
    if n_cells < 1000:
        raise RuntimeError(f"train-ячеек слишком мало для декорреляции: {n_cells}")
    out = {}
    for a, c in combos(ORDER):
        sa = pd.Series(r[a][cells]).rank().to_numpy()
        sc = pd.Series(r[c][cells]).rank().to_numpy()
        rho = float(np.corrcoef(sa, sc)[0, 1])
        out[f"{a}~{c}"] = {"rho": round(rho, 6), "abs_rho": round(abs(rho), 6)}
    return {"pairs": out, "n_train_cells": int(n_cells)}


def select_set(corr: dict) -> list:
    """MAPLE: обход ORDER; включаем, если |rank-corr| с каждым уже включённым <= CORR_MAX."""
    chosen: list[str] = []
    for lab in ORDER:
        ok = True
        for prev in chosen:
            rho = corr["pairs"].get(_pair_key(prev, lab))
            if rho is not None and rho["abs_rho"] > CORR_MAX:
                ok = False
                break
        if ok:
            chosen.append(lab)
    return chosen


def build_ensemble(r: dict, sel: list) -> np.ndarray:
    """G_ens = mean(rank_pct по включённым), где все включённые конечны, иначе NaN."""
    if not sel:
        raise RuntimeError("пустое множество ансамбля")
    fin = np.ones(r["B1"].shape, dtype=bool)
    for lab in sel:
        fin &= np.isfinite(r[lab])
    G = np.full(r["B1"].shape, np.nan, dtype=np.float64)
    if fin.any():
        G[fin] = np.mean([r[lab][fin] for lab in sel], axis=0)
    return G


def run_battery(score_path, n_workers: int, placebo_n: int) -> dict:
    """Один прогон frozen-батареи на score-файле (как B1)."""
    b._shared.cache_clear()          # lru_cache накоплен по старому _SCORE_PATH — сброс
    rep = b.run_experiment(score_path=str(score_path), n_workers=n_workers,
                           use_pool=True, placebo_n=placebo_n)
    rep["payload_sha256"] = b.a1._payload_sha(rep)
    return {
        "payload_sha256": rep["payload_sha256"],
        "deployment": b.a1._py(rep["deployment"]),
        "book": b.a1._py(rep["canon"]["book"]),
        "segments": b.a1._py(rep["canon"]["segments"]),
        "ci_lb": rep["canon"]["ci"]["lb"],
        "ci": b.a1._py(rep["canon"]["ci"]),
        "placebo_n": int(rep["placebo"]["n_perm"]),
        "placebo_p": rep["placebo"]["p_deployment"],
        "pbo": b.a1._py(rep["pbo"])["pbo"],
        "by_year": b.a1._py({k: v["mean"] for k, v in
                             rep["canon"]["by_year"].items()}),
        "verdict": rep["verdict"],
        "n_test_read": int(rep["splits"]["n_test_read"]),
        "score_path": str(score_path),
    }


def deployment_month_series(score_path, sh: dict, cfg_dep: dict) -> pd.Series:
    """Месячная серия deployment-книги (тот же путь, что батарея: _run_judge -> monthly_series).

    Реконструкция через штатные помощники батареи — не форк; используется для попарной
    разницы месяц-серий (ворота C0 «Δ CI LB > 0»).
    """
    with np.load(score_path) as z:
        G = np.asarray(z["G"], dtype=np.float64)
    thr = b.gate_threshold(sh, G, float(cfg_dep["q"]))
    Gdep = b.mask_gate(G, thr)
    res = b._run_judge(sh, cfg_dep, Gdep, allow=sh["M_BOTH"], tag="c0-recon")
    assert res.audit["n_test_in_aggregates"] == 0
    d0 = pd.Timestamp(np.asarray(sh["hidx_dt"]).min())
    mo = b.monthly_series(res.eq, sh["hidx_dt"], d0, b.VAL_END_TS)
    return mo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEF_OUT))
    ap.add_argument("--components", action="store_true",
                    help="считать референсные книги компонентов (3 прогона батареи)")
    ap.add_argument("--placebo-n", type=int, default=b.PLACEBO_N)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--compare", default=None,
                    help="stem канона: RERUN байт-в-байт (payload + G-матрица)")
    a = ap.parse_args(argv)

    if a.placebo_n < 100:
        raise SystemExit("--placebo-n < 100 нарушает гейт placebo_n >= 100")
    out = ROOT / pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- A. компоненты + знаковые ранги ------------------------------------------
    comp = load_component(ORDER)
    r = {lab: signed_rank_component(comp[lab]) for lab in ORDER}

    # ---- панель батареи (для train-маски) ---------------------------------------
    b._SCORE_PATH = str(G_B1_NPZ)
    b._FIXTURE = None
    sh = b._shared()
    if (sh["n"], sh["m"]) != SHAPE:
        raise AssertionError(f"панель {sh['n'], sh['m']} != {SHAPE}")
    n_test_days = int((np.asarray(sh["hidx_dt"]) > sh["val_end"]).sum())
    if n_test_days != 0:
        raise AssertionError(f"n_test_days={n_test_days} != 0 (test читать запрещено, ADR-0044)")

    # ---- B. декорреляция (train-only, знаковые ранги) + выбор S -------------------
    corr = rank_corr_train_only(r, sh)
    sel = select_set(corr)
    selected_all = bool(len(sel) == len(ORDER))

    # ---- C. G_ens ----------------------------------------------------------------
    G = build_ensemble(r, sel)
    n_finite = int(np.isfinite(G).sum())

    # ---- компонентные score-обёртки (key G) для батареи ---------------------------
    comp_dir = ROOT / ".tmp" / "c0_components"
    comp_dir.mkdir(parents=True, exist_ok=True)
    score_paths = {}
    for lab in ORDER:
        p = comp_dir / f"G_{lab}.npz"
        np.savez(p, G=np.asarray(comp[lab], dtype=np.float64),
                 provenance=f"component {lab} -> key G (C0 wrapper, {p.name})")
        score_paths[lab] = p

    prov = {
        "kind": "C0 L2-ensemble (T-20261228-109/C0, пре-рег AMEND-C0)",
        "key": "G",
        "method": "signed per-slot rank: sign(G)*pct-rank(|G|) -> равный ранк-средний по включённым (MAPLE |rank-corr|<=0.70)",
        "corr_max": CORR_MAX,
        "order": list(ORDER),
        "selected": list(sel),
        "selected_all": selected_all,
        "decorr_pairs": corr["pairs"],
        "n_train_cells": corr["n_train_cells"],
        "components": {lab: str(p.relative_to(ROOT)) for lab, p in
                       zip(("B1", "gbdt70", "n1"), (G_B1_NPZ, G_GBDT_NPZ, G_N1_NPZ))},
        "shape": list(G.shape),
        "n_finite": n_finite,
    }
    score_npz = out.parent / f"{out.name}.S.npz"
    np.savez(score_npz, G=np.asarray(G, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))

    # ---- RERUN-предпроверка G (до батареи): канон-файл кормит батарею --------------
    rerun_ctx = None
    battery_score = score_npz
    if a.compare:
        base = pathlib.Path(a.compare)
        base_p = json.loads(base.with_suffix(".payload.json").read_text(encoding="utf-8"))
        baseG = np.load(ROOT / base_p["score_npz"])["G"]
        if not np.array_equal(np.isfinite(G), np.isfinite(baseG)):
            raise AssertionError("G finite-маски не совпадают (канон==RERUN)")
        both = np.isfinite(G) & np.isfinite(baseG)
        dmax = float(np.max(np.abs(np.asarray(G, dtype=np.float64)[both]
                                   - np.asarray(baseG, dtype=np.float64)[both])))
        if not np.isfinite(dmax) or dmax > 1e-9:
            raise AssertionError(f"G mismatch max|dG|={dmax:.3e} > 1e-9")
        # батарея кормится канон-файлом скора — score_path байт-идентичен канону
        battery_score = ROOT / base_p["score_npz"]
        rerun_ctx = {"base": str(base), "max_dG": dmax}

    # ---- E. книги компонентов (референс, если --components) -----------------------
    comp_refs = {}
    if a.components:
        for lab in ORDER:
            comp_refs[lab] = run_battery(score_paths[lab], a.n_workers, a.placebo_n)

    # ---- F. книга ансамбля (канон) ------------------------------------------------
    ens_ref = run_battery(battery_score, a.n_workers, a.placebo_n)

    # ---- ворота C0 ------------------------------------------------------------------
    max_comp = max((v["book"]["mean_pct"] for v in comp_refs.values()
                    if v["book"]["mean_pct"] is not None),
                   default=None) if comp_refs else None
    mean_ens = ens_ref["book"]["mean_pct"]
    if max_comp is None:
        gate_mean = None
        delta_ci_lb = None
        gate_delta_ci = None
    else:
        gate_mean = bool(mean_ens > max_comp)
        # Δ CI LB: попарная разница месяц-серий deployment-книг (max-компонент vs ансамбль)
        cfg_dep = b._cfg(ens_ref["deployment"]["k"], ens_ref["deployment"]["q"])
        mo_ens = deployment_month_series(battery_score, sh, cfg_dep)
        # самопроверка: ci_bootstrap(mo_ens) == ci_lb батареи (интегритет реконструкции)
        ci_recon = a1.ci_bootstrap(mo_ens, B=CI_B, seed=CI_SEED, q=CI_Q)
        if ci_recon["lb"] is not None and ens_ref["ci_lb"] is not None:
            if abs(float(ci_recon["lb"]) - float(ens_ref["ci_lb"])) > 0.01:
                raise AssertionError(
                    f"реконструкция месяц-серии не совпала с батареей: "
                    f"ci_recon {ci_recon['lb']} != battery {ens_ref['ci_lb']}")
        max_lab = max(comp_refs, key=lambda k: comp_refs[k]["book"]["mean_pct"])
        mo_comp = deployment_month_series(score_paths[max_lab], sh, cfg_dep)
        delta = mo_ens.reindex(mo_comp.index).to_numpy(dtype=float) \
            - mo_comp.reindex(mo_ens.index).to_numpy(dtype=float)
        ci_delta = a1.ci_bootstrap(pd.Series(delta), B=CI_B, seed=CI_SEED, q=CI_Q)
        delta_ci_lb = ci_delta["lb"]
        gate_delta_ci = bool(delta_ci_lb is not None and delta_ci_lb > 0)

    gate_pbo = bool(ens_ref["pbo"] is not None and ens_ref["pbo"] <= GATE_PBO)
    gate_placebo_n = bool(ens_ref["placebo_n"] >= GATE_PLACEBO_N)
    gate_cost = bool(ens_ref["book"]["cost_drag_pct"] is not None
                     and ens_ref["book"]["cost_drag_pct"] <= GATE_COST)
    gates = {
        "gate_mean_ens_gt_max": gate_mean,
        "mean_ens": round(mean_ens, 6),
        "mean_max_comp": (round(max_comp, 6) if max_comp is not None else None),
        "gate_delta_ci_lb_gt_0": gate_delta_ci,
        "delta_ci_lb": (round(delta_ci_lb, 4) if delta_ci_lb is not None else None),
        "delta_ci_note": "month-block bootstrap B=2000 seed=20261228 на попарной разнице месяц-серий",
        "gate_pbo_le_02": gate_pbo,
        "pbo": ens_ref["pbo"],
        "gate_placebo_n_ge_100": gate_placebo_n,
        "placebo_n": ens_ref["placebo_n"],
        "gate_cost_le_027": gate_cost,
        "cost_drag_pct": ens_ref["book"]["cost_drag_pct"],
    }
    gate_pass = bool(all(v for k, v in gates.items() if k.startswith("gate_")))

    report = {
        "experiment": "surge-c0-ensemble-20261228",
        "pre_reg_ticket": "T-20261228-109/C0 (AMEND-C0)",
        "kind": "C0 L2-ensemble G_B1+G_gbdt70+G_n1 (очередь дальних)",
        "selected": list(sel),
        "selected_all": selected_all,
        "corr": corr,
        "score_npz": str(score_npz.relative_to(ROOT)),
        "score_finite": n_finite,
        "comp_refs": comp_refs,
        "ensemble": ens_ref,
        "c0_gates": gates,
        "gate_pass": gate_pass,
        "elapsed_s": round(time.time() - t0, 1),
    }
    report["payload_sha256"] = payload_sha(report)

    # ---- RERUN-сравнение (канон==RERUN) -------------------------------------------
    if a.compare:
        base_b = base_p.get("ensemble")
        batt_ok = bool(base_b is not None
                       and base_b.get("payload_sha256") == ens_ref["payload_sha256"])
        if not batt_ok:
            raise AssertionError("battery payload_sha256 mismatch (канон==RERUN)")
        if payload_sha(base_p) != report["payload_sha256"]:
            raise AssertionError(f"payload mismatch: {payload_sha(base_p)[:16]} "
                                 f"{report['payload_sha256'][:16]}")
        report["rerun"] = {**rerun_ctx, "payload_matches": True,
                           "battery_payload_matches": batt_ok}

    # ---- write reports --------------------------------------------------------------
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [
        "# surge-c0-ensemble-20261228 — C0 L2-ансамбль G_B1+G_gbdt70+G_n1 (T-20261228-109/C0)",
        "",
        f"payload `{report['payload_sha256'][:8]}…` | selected {list(sel)} | "
        f"selected_all {selected_all} | n_finite {n_finite} | n_test_read {ens_ref['n_test_read']}",
        "",
        "## Декорреляция (train-only, |rank-corr| <= 0.70, MAPLE)",
        f"- `{json.dumps(corr['pairs'], ensure_ascii=False)}` · n_train_cells {corr['n_train_cells']}",
        "",
        "## Ворота C0 (кирпич)",
        f"- `{json.dumps(gates, ensure_ascii=False)}`",
        f"- C0 gate_pass: **{gate_pass}**",
        "",
        "## Ансамбль (батарея frozen, судья v5)",
        f"- книга `{json.dumps(ens_ref['book'], ensure_ascii=False)}`",
        f"- deployment `{json.dumps(ens_ref['deployment'], ensure_ascii=False)}` · CI LB {ens_ref['ci_lb']}"
        f" · placebo p {ens_ref['placebo_p']} (n={ens_ref['placebo_n']}) · PBO {ens_ref['pbo']}",
        f"- verdict: {ens_ref['verdict']}",
        "",
        "## Компоненты (референс книги)",
        f"- `{json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('book', 'ci_lb', 'placebo_p', 'pbo', 'n_test_read')} for k, v in comp_refs.items()}, ensure_ascii=False)}`",
        "",
        "## Аудит",
        f"- n_test_read: {ens_ref['n_test_read']} · rerun `{json.dumps(report.get('rerun'), ensure_ascii=False)}`",
        "",
        "> test не читается (ADR-0044). Канон==RERUN байт-в-байт (payload + G).",
    ]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({
        "payload_sha256": report["payload_sha256"],
        "selected": list(sel), "selected_all": selected_all,
        "corr": corr["pairs"], "n_finite": n_finite,
        "c0_gates": gates, "gate_pass": gate_pass,
        "mean_ens": mean_ens, "mean_max_comp": max_comp,
        "pbo": ens_ref["pbo"], "placebo_n": ens_ref["placebo_n"],
        "cost": ens_ref["book"]["cost_drag_pct"],
        "n_test_read": ens_ref["n_test_read"],
        "rerun": report.get("rerun"),
        "elapsed_s": report["elapsed_s"],
    }, ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"), "score", score_npz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
