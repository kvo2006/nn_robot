r"""L16 — DIRECTIONAL-RESIDUAL: усиливаем измеренный направленный остаток (T-20261231-L16, пре-рег ДО прогона).

Контекст (ADR-0085/0086): 7 подтверждений «IC — узкое место». L15 (VOL-ONLY ablation) показал: волатильность —
доминирующий по r_w механизм книги N5 (81 % r_w, V-arm IC24≈0 — асимметрия выплаты, не навык), НО существует
**отдельный слабый направленный остаток** (D-arm, dir только: mean 0.450/27.36/IC24 0.009/vol_sel 0.34), а
R-arm (vol+magnitude) разрушает книгу. L16 — прямой тест PLAN-20261230 §3 (контракт PARTIAL → «измерить и, если
можно, усилить остаток»): **можно ли усилить направленную информацию уже-доступными конструкциями на том же
часовом массиве g5 (без новых данных, ADR-0068) так, чтобы IC24 ≥ 0.025 (сигнальная планка) и книга выросла?**
Если да — повтор N5 с усиленным набором (потенциальный кандидат-контур); если нет — направленный контур
закрывается честно числами (8-е подтверждение IC-узкого-места), и на доступных данных (ADR-0068) рычаги
исчерпаны → терминал плана на доступных данных с письменной причиной (зона владельца L9/новые данные — ADR-0080).

Дизайн (фиксирован ДО прогона, никакого выбора под результат):
  - Субстрат/таргет/фолды/модель/судья — бит-в-бит N5: g5-20261230 (adjusted, 51 фича), таргет ``trend_ret_8``,
    фолды g5-20261230-cvext 1..7, GBDT ``xgb_md6_lr03_n800`` (CUDA), судья v6 канон N5 (k4/H24/dec .65/floor
    −2%/guards/TP=4SL, cost 7.25). n_test=0 (assert), панель ≤2025-04-23.
  - Новые конструкции (12), все PIT (данные ≤ сигнального времени T; кросс-секционные ранги per-slot, интер-акции
    существующих фич g5 — причинных, лаг-фичи уже в прошлом). Индексы фич-источников вычисляются по
    feature_names в runtime (SRC_NAMES), без хардкод-индексов:
      1  r_ovn_cs     xs-rank(ret_overnight)                 7  rov_mktUP   ret_overnight·I(ew_mkt_ret_1h>0)
      2  r_intra_cs   xs-rank(ret_intraday)                 8  r1h_open    ret_1h·I(hour_OPEN)
      3  r_mom5_cs    xs-rank(mom_5)                        9  r1h_close   ret_1h·I(hour_CLOSE)
      4  r_mom20_cs   xs-rank(mom_20)                      10  rev1h_l1    −ret_1h_l1 (разворот)
      5  r1h_mktUP    ret_1h·I(ew_mkt_ret_1h>0)           11  mom5_sgn1h  mom_5·sign(ret_1h)
      6  r1h_mktDN    ret_1h·I(ew_mkt_ret_1h<0)           12  r_xsmkt_cs  xs-rank(ret_xs_mkt)
  - Руки (единственная переменная — состав фич):
      C  51                          — контроль parity (обязан Δ=0 к N1 0.927/36.41/1350)
      A  51 + 12 = 63                — гипотеза «усиленный направленный набор»
      D2 26 (dir L15) + 12 = 38      — диагностика «остаток в изоляции усиливается?»
  - Никаких magnitude/risk-добавок (R-arm L15 разрушил книгу): только направленные/ранговые конструкции.

Контракт-вердикт (пре-рег, фиксирован; parity C — обязательный гейт ДО выводов):
  - parity C Δ=0; если нет — стоп (return 2).
  - CONFIRMED (остаток усиливаем): IC24_A ≥ 0.025 ∧ mean_A ≥ 0.927·1.05 ∧ vol_sel_A ≤ 0.50 (не «снова добыча
    волатильности») → повтор N5 с набором A (обучение 85 %, ворота N5), потенциальный кандидат-контур.
  - PARTIAL: IC24_A ≥ 0.025, но книга не бьёт канон (mean_A < 0.927·1.05) → направленная информация выросла,
    потолок gating держит → направленный контур закрыт числом, терминал плана на доступных данных.
  - FAIL: IC24_A < 0.025 → остаток НЕ усиливается доступными конструкциями (8-е подтверждение IC-узкого-места)
    → закрыть направленный контур; на доступных данных рычагов нет → терминал плана с числом и письменной
    причиной (зона владельца: L9 FORTS ADR-0080 / новые данные — по решению владельца, ADR-0068).
  - Диагностика: D2 (IC24_D2/mean_D2/r_w_D2), по-годово A vs C, vol_sel всех рук.

Запуск (CUDA, fail-fast RULES §6):
    .\\scripts\\run.ps1 scripts\\diag\\g8_l16_dirres_20261231.py [--smoke] [--skip-existing]
Отчёт: reports/g8-l16-dirres-20261231.{json,md}; скоры: reports/_ver_a1_l16-scores/*.S.npz.
test не читается (n_test=0).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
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

import g6_train_eval_20261230 as H6  # noqa: E402

SEED = 20261231
DT = np.float32
G5N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
SCORES_DIR = ROOT / "reports/_ver_a1_l16-scores"
REPORT = ROOT / "reports/g8-l16-dirres-20261231"

CONFIG = "xgb_md6_lr03_n800"
TARGET = "trend_ret_8"
N1_CTRL = dict(mean=0.927, r_w=36.41, n=1350)
TOL = 0.02
IC24_GATE = 0.025
MEAN_MULT = 1.05

# --- L15-состав (для D-субстрата = C \ R, как в L15) ---
VOL_NAMES = ["rv_5", "rv_15", "rv_60", "rv_5_z", "rv_15_z", "rv_60_z",
             "atr_own", "rv_15_l1", "rv_60_l1"]
RISK_NAMES = ["range_pos", "ew_mkt_vol_z", "dispersion", "overnight_gap_z", "log_value",
              "vol_z", "val_z", "vwap_dev", "vwap_dev_l1", "vwap_dev_l2", "vwap_dev_l3",
              "vol_z_l1", "vol_z_l2", "vol_z_l3", "rank_vol_z", "rank_vwap_dev"]
R_NAMES = VOL_NAMES + RISK_NAMES

# --- имена фич-источников (индексы вычисляются по feature_names в runtime, как в L15) ---
SRC_NAMES = ("ret_overnight", "ret_intraday", "mom_5", "mom_20", "ret_1h",
             "ret_1h_l1", "ew_mkt_ret_1h", "ret_xs_mkt", "hour_OPEN", "hour_CLOSE")

NEW_NAMES = [
    "r_ovn_cs", "r_intra_cs", "r_mom5_cs", "r_mom20_cs",
    "r1h_mktUP", "r1h_mktDN", "rov_mktUP", "r1h_open", "r1h_close",
    "rev1h_l1", "mom5_sgn1h", "r_xsmkt_cs",
]

ARMS = {
    "C": dict(kind="all", label="ALL 51 (parity-контроль)"),
    "A": dict(kind="all_plus", label="51 + 12 dir-конструкций = 63 (гипотеза)"),
    "D2": dict(kind="sub_plus", label="D-субстрат 26 (C\\R L15) + 12 dir = 38 (диагностика)"),
}


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def git_sha() -> str:
    import subprocess
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=str(ROOT)).stdout.strip()


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _nvidia() -> str:
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
        return out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else "n/a"
    except Exception:  # noqa: BLE001
        return "n/a"


# ---------- новые направленные конструкции (все PIT) ----------
def _prod_col(X: np.ndarray, i_col: int, i_cond: int, cond: float, use_gt: bool) -> np.ndarray:
    col = np.asarray(X[:, i_col], dtype=np.float64)
    cnd = np.asarray(X[:, i_cond], dtype=np.float64)
    mask_gt = cnd > cond if use_gt else cnd < cond
    fin = np.isfinite(col) & np.isfinite(cnd)
    out = np.full(col.shape, np.nan, dtype=np.float64)
    out[fin & mask_gt] = col[fin & mask_gt] * 1.0
    return out


def _xs_rank(col: np.ndarray, slot: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(col, dtype=np.float64))
    return s.groupby(pd.Series(np.asarray(slot, dtype=np.int64))).rank(
        pct=True, method="average").to_numpy(dtype=np.float64)


def build_new_features(base: dict, fn: list[str]) -> np.ndarray:
    """12 направленных конструкций из СУЩЕСТВУЮЩИХ фич g5 (raw X, до impute). Возврат (N,12) float32."""
    X = np.asarray(base["X"], dtype=np.float64)
    slot = np.asarray(base["slot_row"], dtype=np.int64)
    idx = {n: i for i, n in enumerate(fn)}
    for n in SRC_NAMES:
        assert n in idx, f"нет фичи-источника {n}"
    i = idx  # by-name lookup (без хардкод-индексов, устойчиво к порядку feature_names)
    assert len(fn) == 51, f"g5 features != 51: {len(fn)}"

    cols = np.column_stack([
        _xs_rank(X[:, i["ret_overnight"]], slot),    # r_ovn_cs
        _xs_rank(X[:, i["ret_intraday"]], slot),     # r_intra_cs
        _xs_rank(X[:, i["mom_5"]], slot),            # r_mom5_cs
        _xs_rank(X[:, i["mom_20"]], slot),           # r_mom20_cs
        _prod_col(X, i["ret_1h"], i["ew_mkt_ret_1h"], 0.0, True),     # r1h_mktUP
        _prod_col(X, i["ret_1h"], i["ew_mkt_ret_1h"], 0.0, False),    # r1h_mktDN
        _prod_col(X, i["ret_overnight"], i["ew_mkt_ret_1h"], 0.0, True),  # rov_mktUP
        _prod_col(X, i["ret_1h"], i["hour_OPEN"], 0.0, True),         # r1h_open
        _prod_col(X, i["ret_1h"], i["hour_CLOSE"], 0.0, True),        # r1h_close
        -np.asarray(X[:, i["ret_1h_l1"]], dtype=np.float64),          # rev1h_l1
        np.asarray(X[:, i["mom_5"]], dtype=np.float64)
        * np.sign(np.asarray(X[:, i["ret_1h"]], dtype=np.float64)),   # mom5_sgn1h
        _xs_rank(X[:, i["ret_xs_mkt"]], slot),       # r_xsmkt_cs
    ])
    return np.ascontiguousarray(cols, dtype=DT)


def arm_subset(base: dict, fnames_all: list, sel: list[int], extra: np.ndarray | None,
               extra_names: list[str]) -> dict:
    d = dict(base)
    Xf = np.asarray(base["X"], dtype=DT)
    if extra is None:
        d["X"] = np.ascontiguousarray(Xf[:, sel], dtype=DT)
        d["feature_names"] = [fnames_all[i] for i in sel]
    else:
        d["X"] = np.ascontiguousarray(np.column_stack([np.asarray(Xf[:, sel], dtype=DT),
                                                       np.asarray(extra, dtype=DT)]), dtype=DT)
        d["feature_names"] = [fnames_all[i] for i in sel] + list(extra_names)
    d["n_features"] = d["X"].shape[1]
    return d


def make_arm_data(base: dict, fnames_all: list, new: np.ndarray, arm: str) -> dict:
    by_name = {n: i for i, n in enumerate(fnames_all)}
    r_sel = {by_name[n] for n in R_NAMES}
    if arm == "C":
        return arm_subset(base, fnames_all, list(range(len(fnames_all))), None, [])
    if arm == "A":
        return arm_subset(base, fnames_all, list(range(len(fnames_all))), new, NEW_NAMES)
    # D2 = (C \ R) = dir-субстрат L15 + новые
    sel = [i for i in range(len(fnames_all)) if i not in r_sel]
    return arm_subset(base, fnames_all, sel, new, NEW_NAMES)


def train_and_save(data: dict, arm: str, gpu_before: str) -> dict:
    axis = {"name": TARGET, "target": TARGET, "kind": "reg"}
    G, oof, meta = H6.train_score(data, CONFIG, axis, device="cuda:0")
    spec = ARMS[arm]
    prov = {
        "ticket": "T-20261231-L16", "arm": arm, "label": spec["label"],
        "target": TARGET, "config": CONFIG, "seed": SEED,
        "n_features": int(data["n_features"]),
        "features": list(data["feature_names"]),
        "cs_center": "G[s,c]=pred−nanmean(pred,row)", "oof_folds": "1..7 ext CV (cvext)",
        "training": "xgb hist/cuda (fail-fast RULES §6); impute/CS-center — g5_target_train",
        "n_finite": int(np.isfinite(G).sum()),
        "oof_sha256": hashlib.sha256(np.asarray(oof, dtype=np.float64).tobytes()).hexdigest()[:16],
        "gpu_util_before": gpu_before,
    }
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    tag = {"C": "C_all51", "A": "A_all63_dir12", "D2": "D2_sub38_dir12"}[arm]
    path = SCORES_DIR / f"{tag}.S.npz"
    np.savez(path, G=np.asarray(G, dtype=np.float64),
             oof=np.asarray(oof, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))
    return {"path": path, "G": G, "oof": oof, "meta": meta, "prov": prov, "tag": tag}


def vol_sel_simple(G: np.ndarray, RV: np.ndarray) -> float | None:
    m = np.isfinite(G) & np.isfinite(RV)
    if m.sum() < 1000:
        return None
    a = np.abs(np.asarray(G, dtype=np.float64))[m]
    v = np.asarray(RV, dtype=np.float64)[m]
    return round(float(np.corrcoef(a, v)[0, 1]), 4)


def fmt(f, nd=3):
    return None if f is None else round(float(f), nd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args(argv)
    todo = ("C", "A") if a.smoke else ("C", "A", "D2")
    t0 = time.time()

    if not torch.cuda.is_available() and not a.skip_existing:
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")

    H6.g5t().set_determinism()
    base = H6.g5t().load_dataset()
    fnames_all = list(base["feature_names"])
    assert len(fnames_all) == 51, f"g5 features != 51: {len(fnames_all)}"
    panel_max = str(pd.Timestamp(max(pd.Timestamp(d) for d in base["day"])).date())
    assert pd.Timestamp(panel_max) <= pd.Timestamp("2025-04-23"), f"панель > {panel_max}"
    assert not (base["index"]["split"] == "test").any(), "test в датасете (запрещено)"
    print(f"L16 grid: n {base['n_obs']} · features {len(fnames_all)} · panel {panel_max} · "
          f"n_test=0", flush=True)

    new = build_new_features(base, fnames_all)  # (N,12)
    print(f"[features] 12 dir-конструкций построено: {NEW_NAMES}", flush=True)
    for arm in todo:
        d = make_arm_data(base, fnames_all, new, arm)
        print(f"[arm] {arm} {ARMS[arm]['label']}: n_features {d['n_features']}",
              flush=True)
        assert len(set(d["feature_names"])) == len(d["feature_names"]), "дубли имён фич"

    # rv_60 для vol_sel — adjusted, канон-инструмент (консистентно L13/L15: canon 0.4231)
    RV = np.full((H6.g5t().N_SLOTS, H6.g5t().N_NAMES), np.nan, dtype=np.float64)
    i_rv = fnames_all.index("rv_60")
    rv_vals = np.asarray(base["X"][:, i_rv], dtype=np.float64)
    fin_rv = np.isfinite(rv_vals)
    RV[base["slot_row"][fin_rv], base["name_col"][fin_rv]] = rv_vals[fin_rv]

    gpu_before = _nvidia()
    trained: dict[str, dict] = {}
    for arm in todo:
        tag = {"C": "C_all51", "A": "A_all63_dir12", "D2": "D2_sub38_dir12"}[arm]
        p_existing = SCORES_DIR / f"{tag}.S.npz"
        if a.skip_existing and p_existing.is_file():
            Gp = np.asarray(np.load(p_existing)["G"])
            trained[arm] = dict(path=p_existing, G=Gp, skipped=True, tag=tag)
            print(f"... {tag}: skip-existing ({p_existing.name})", flush=True)
            continue
        t_arm = time.time()
        d = make_arm_data(base, fnames_all, new, arm)
        res = train_and_save(d, arm, gpu_before)
        trained[arm] = res
        print(f"=== L16 train {arm} ({tag}, {d['n_features']} фич): "
              f"{time.time()-t_arm:.1f}s · n_finite {np.isfinite(res['G']).sum()}", flush=True)

    ctx = H6.EvalContext()
    rows: dict[str, dict] = {}
    for arm in todo:
        er = ctx.evaluate(trained[arm]["path"])
        st = er["stats"]
        r = dict(
            mean_pct=fmt(st["mean_pct"]), p5=fmt(st["p5"]), worst=fmt(st["worst"]),
            maxDD=fmt(st["maxDD"]), n=int(st["n"]), T=fmt(st.get("turnover_T_Nav_per_month")),
            cost=fmt(st["cost"]), c_bp=fmt(st["c_bp"]), r_w_bp=fmt(st["r_w_bp"]),
            n_test=int(st["n_test"]),
            ic8=fmt(H6.ic_all(er, 8)), ic24=fmt(H6.ic_all(er, 24)),
            by_year={str(y): {kk: (round(float(v), 3) if isinstance(v, float) else int(v))
                              for kk, v in dict(er["by_year"][str(y)]).items()}
                     for y in range(2019, 2026) if str(y) in er["by_year"]})
        Gp = ctx.gj.load_score_matrix(trained[arm]["path"], (ctx.panel.n, ctx.panel.m))
        r["vol_sel"] = vol_sel_simple(Gp, RV)
        rows[arm] = r
        print(f"[book] {arm}: mean {r['mean_pct']} · r_w {r['r_w_bp']} · IC24 {r['ic24']} · "
              f"vol_sel {r['vol_sel']}", flush=True)

    c = rows["C"]
    parity = dict(
        mean_diff=round(c["mean_pct"] - N1_CTRL["mean"], 4),
        r_w_diff=round((c["r_w_bp"] or 0.0) - N1_CTRL["r_w"], 3),
        n_diff=int(c["n"] - N1_CTRL["n"]),
        pass_=bool(abs(c["mean_pct"] - N1_CTRL["mean"]) <= 0.01
                   and abs((c["r_w_bp"] or 0.0) - N1_CTRL["r_w"]) <= 0.1
                   and abs(c["n"] - N1_CTRL["n"]) <= N1_CTRL["n"] * TOL))
    if not parity["pass_"]:
        print(md := render_md(dict(
            step="L16 DIRECTIONAL-RESIDUAL (T-20261231-L16)", date="2026-12-31", seed=SEED,
            config=CONFIG, target=TARGET, git_sha=git_sha(),
            arms={a: ARMS[a] for a in todo}, parity=parity,
            rows={a: rows[a] for a in todo}, contract={}, verdict=dict(
                level="PARITY-FAIL",
                note="контроль C не прошёл parity — инструмент невалиден, выводы о L16 невозможны"),
            elapsed_s=round(time.time() - t0, 1))), flush=True)
        return 2

    # --- контракт L16 (пре-рег; ключ — IC24_A ≥ 0.025 — «направленная информация», не vol-добыча) ---
    A = rows["A"]
    d2 = rows.get("D2")
    ic24_a = A["ic24"] or 0.0
    mean_a = A["mean_pct"] or -9.0
    vol_sel_a = A["vol_sel"] or 0.0
    gate_ic = bool(ic24_a >= IC24_GATE)
    gate_mean = bool(mean_a >= N1_CTRL["mean"] * MEAN_MULT)
    gate_vol = bool(vol_sel_a <= 0.50)
    if not gate_ic:
        verdict = ("FAIL", "остаток НЕ усиливается: IC24_A < 0.025 (8-е подтверждение IC-узкого-места) → "
                   "направленный контур закрыт числом; на доступных данных (ADR-0068) рычаги книг N5 исчерпаны → "
                   "терминал плана на доступных данных (ворота N5/test не меняются; test не читался)")
    elif gate_ic and gate_mean and gate_vol:
        verdict = ("CONFIRMED", "IC24_A ≥ 0.025 ∧ mean_A ≥ 0.927·1.05 ∧ vol_sel_A ≤ 0.50 — направленный остаток "
                   "усилен, не-vol-механизм; следующий шаг — повтор N5 с набором A (обучение на 85 %, ворота N5, "
                   "затем тест-парк ADR-0044)")
    else:
        verdict = ("PARTIAL_IC-UP", "IC24_A ≥ 0.025 (направленная информация выросла), но книга не бьёт канон "
                   "(mean_A < 0.927·1.05 или vol_sel_A > 0.50) → потолок gating держит; направленный контур "
                   "закрыт числом, терминал плана на доступных данных")

    out = dict(
        step="L16 DIRECTIONAL-RESIDUAL: с 12 PIT-конструкциями на g5 (T-20261231-L16, пре-рег)",
        date="2026-12-31", seed=SEED, config=CONFIG, target=TARGET, git_sha=git_sha(),
        new_names=NEW_NAMES, n_new=len(NEW_NAMES),
        contract=dict(ic24_gate=IC24_GATE, mean_mult=MEAN_MULT, vol_sel_cap=0.50),
        arms={a: ARMS[a] for a in todo},
        parity=parity,
        rows={arm: rows[arm] for arm in todo},
        A_gates=dict(ic24=gate_ic, mean=gate_mean, vol_sel=gate_vol,
                     ic24_val=fmt(ic24_a), mean_val=fmt(mean_a),
                     mean_target=round(N1_CTRL["mean"] * MEAN_MULT, 3), vol_sel_val=fmt(vol_sel_a)),
        D2_diag=None if d2 is None else dict(ic24=d2["ic24"], mean=d2["mean_pct"], r_w=d2["r_w_bp"],
                                             vol_sel=d2["vol_sel"]),
        verdict=dict(level=verdict[0], note=verdict[1]),
        elapsed_s=round(time.time() - t0, 1),
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT.with_suffix(".md").write_text(render_md(out), encoding="utf-8")
    print(render_md(out), flush=True)
    return 0 if gate_ic else 2 if verdict[0] == "FAIL" else 0


def render_md(o: dict) -> str:
    L = []
    L.append(f"# L16 — DIRECTIONAL-RESIDUAL: 12 PIT-конструкций на g5 "
             f"({o['config']}, {o['target']}, seed {o['seed']})")
    L.append("")
    L.append("**Гипотеза (пре-рег T-20261231-L16, TRIALS, ДО прогона):** L15 измерил слабый направленный остаток "
             "D (mean 0.450/IC24 0.009); усилим его 12 уже-доступными направленными конструкциями "
             "(xs-ранги задержанных доходностей, market/hour/sign-интеракции). Ключ — IC24_A ≥ 0.025 "
             "(направленная информация), не только книга.")
    L.append("")
    L.append(f"- git `{o.get('git_sha')}` · руки: " +
             "; ".join(f"{a} {v['label']}" for a, v in o.get("arms", {}).items()))
    if "parity" in o:
        L.append(f"- parity контроля C: mean **{o['rows']['C']['mean_pct']}** / r_w "
                 f"**{o['rows']['C']['r_w_bp']}** / n {o['rows']['C']['n']} vs N1 {o['parity']} "
                 f"(обязателен pass)")
    L.append("")
    if "contract" in o:
        L.append(f"**Контракт:** IC24_A ≥ {o['contract']['ic24_gate']} ∧ mean_A ≥ "
                 f"{o['contract']['mean_mult']}×0.927 ∧ vol_sel_A ≤ {o['contract']['vol_sel_cap']} "
                 f"→ CONFIRMED (повтор N5); IC24 ≥ порог, книга нет → PARTIAL; IC24 < порог → FAIL "
                 f"(терминал направленного контура). Новые фичи: {', '.join(o['new_names'])}.")
        L.append("")
    L.append("| рука | состав | mean %/м | r_w бп | IC24 | IC8 | vol_sel | n | T | maxDD |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, v in o.get("arms", {}).items():
        r = o["rows"][arm]
        L.append(f"| {arm} | {v['label']} | {r['mean_pct']} | {r['r_w_bp']} | {r['ic24']} | "
                 f"{r['ic8']} | {r['vol_sel']} | {r['n']} | {r['T']} | {r['maxDD']} |")
    L.append("")
    if "A_gates" in o:
        g = o["A_gates"]
        L.append(f"**A-гейты:** IC24 {g['ic24_val']} ≥ 0.025 → {g['ic24']} · mean {g['mean_val']} "
                 f"≥ {g['mean_target']} → {g['mean']} · vol_sel {g['vol_sel_val']} ≤ 0.50 → {g['vol_sel']}.")
    if o.get("D2_diag"):
        d2 = o["D2_diag"]
        L.append(f"**D2-диагностика (dir-субстрат 26+12):** IC24 {d2['ic24']} · mean {d2['mean']} · "
                 f"r_w {d2['r_w']} · vol_sel {d2['vol_sel']}.")
    L.append("")
    L.append(f"**ВЕРДИКТ: {o['verdict']['level']}** — {o['verdict']['note']}")
    L.append("")
    for arm in o.get("arms", {}):
        r = o["rows"][arm]
        if "by_year" not in r or not r["by_year"]:
            continue
        L.append(f"### by_year {arm}")
        L.append("")
        L.append("| год | mean %/м | T | r_w бп | n |")
        L.append("|---|---|---|---|---|")
        for y in range(2019, 2026):
            if str(y) in r["by_year"]:
                b = r["by_year"][str(y)]
                L.append(f"| {y} | {b.get('mean_pct')} | {b.get('T')} | {b.get('r_w_bp')} | {b.get('n')} |")
        L.append("")
    L.append(f"Элапс: {o.get('elapsed_s')} с. `test` не читался (n_test=0, assert); CUDA-обучение (RULES §6); "
             "reduced ver 2/2 после прогона.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
