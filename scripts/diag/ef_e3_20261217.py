r"""E3 — FoundryNet Stage B/C on GBDT/TabM (PLAN-20261215k §2.3/§2.6/§4/§5, T-20261215-46).

Adapted to the E1/E2 kills (STATE §3): **no** panel encoder (E2 kill), **no**
channels/path (E1 fed: —), **no** M2.  Pure per-event tabular models on the
frozen sf_ds2 PIT store (`sha 606d00c4…`, train-only, 1524 band events).  The
OOF axis is ``d_ex`` (E1/S1 canonical), purge 21 d, CPCV-6 expanding month
blocks with block 0 skipped (E1 verbatim).  Because all features are intrinsic
to the frozen PIT store, there is **no** cross-source matching — the E2
MEDIUM-tracker «match ≤ day of entry − 1» is satisfied by construction.

Configs (ablations §2.6, each 5 seeds {7,11,15,19,23} × CPCV-6; ensemble =
mean of seed OOF scores -> ``zfam`` -> judge; not best-of-N):

  1. ``gbdt_mse``          GBDT-only, LightGBM regression (deterministic).
  2. ``gbdt_listwise``     GBDT + lambdarank (against ``gbdt_mse`` = «GBDT без
                          listwise»).
  3. ``tabm_mse``          TabM-only, MSE on z_group(net_R) (без listwise/SPO+).
  4. ``tabm_listwise``     TabM + Stage B ListNet (без SPO+).
  5. ``tabm_spop``         TabM full mechanism: Stage B + Stage C SPO+ soft-top-k.
  6. ``tabm_mse_no_adapt`` TabM + MSE, family as plain numeric (**без
                          адаптеров** / FiLM off).

Judge (§4): ``m.sk_stats`` (B=2000 seed 20261214; placebo B=200 seed 20261213)
+ ``m.bk_stats`` for the per-config ensemble.  SK PASS ⇔ point ≥ 0.10 ∧ CI LB >
0 ∧ placebo ≥ q99 ∧ sign SK ≥ ceil(2/3) folds.  Kill: **no config reaches SK
point ≥ 0.05 → the FoundryNet branch is closed (product = X5)**.  Predicted vs
realized Δ via ``m.skill_money_curve`` (±0.25 %/mo tolerance = measurement
error signal).  Multiple comparisons: BH FDR q ≤ 0.10 over the 6 configs.

Determinism ×2: canon -> ``reports/ef-e3-20261217.json``, ``--rerun`` recomputes
-> ``-rerun.json`` with identical ``payload_sha256`` (only ``generated_utc`` /
timing / GPU fields are outside the hash).  TabM on CUDA (bf16 AMP,
deterministic algorithms on, fail-fast without CUDA); GBDT on CPU (< 5 min
total — small tabular fits, RULES §6 justification).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb                                                # noqa: E402
from nn_robot.models import ef_net as en                               # noqa: E402
from nn_robot.signal import ef_metrics as m                            # noqa: E402

SF_DS2 = ROOT / "data/processed/sf_ds2/RUN-20261216-182959-sfds2/sf_ds2.parquet"
# Output routing: EF_E3_OUT_DIR overrides the report dir (used by the
# independent verifier A1 to keep its canon+rerun in .tmp/ without touching
# the author's reports/ — purely operational, does not change the payload).
_OUT_DIR = ROOT / os.environ.get("EF_E3_OUT_DIR", "reports")
OUT_J = _OUT_DIR / "ef-e3-20261217.json"
OUT_MD = _OUT_DIR / "ef-e3-20261217.md"
OUT_J_RERUN = _OUT_DIR / "ef-e3-20261217-rerun.json"
OUT_MD_RERUN = _OUT_DIR / "ef-e3-20261217-rerun.md"

FOLDS = 6
PURGE_DAYS = 21
MIN_FIT = 40
SK_GATE = 0.10
KILL_SK = 0.05
FDR_Q = 0.10
BOOT_B = m.BOOT_B
PLACEBO_B = m.PLACEBO_B
SMOKE_BOOT = 40
SMOKE_PLACEBO = 20
SMOKE_EPOCHS = 8
FULL_EPOCHS = 300
SEEDS = (7, 11, 15, 19, 23)
SMOKE_SEEDS = (7, 11)
DEFAULT_DEVICE = "cuda"

HASH_EXCLUDE = ("generated_utc", "elapsed_s", "gpu_start", "gpu_end", "rerun")

CONFIGS: list[dict] = [
    {"key": "gbdt_mse",          "label": "GBDT-only MSE",
     "kind": "gbdt", "objective": "regression"},
    {"key": "gbdt_listwise",     "label": "GBDT lambdarank",
     "kind": "gbdt", "objective": "lambdarank"},
    {"key": "tabm_mse",          "label": "TabM MSE (без listwise/SPO+)",
     "kind": "tabm", "purpose": 0, "use_film": True},
    {"key": "tabm_listwise",     "label": "TabM listwise Stage B (без SPO+)",
     "kind": "tabm", "purpose": 1, "use_film": True},
    {"key": "tabm_spop",         "label": "TabM SPO+ Stage B+C (full mechanism)",
     "kind": "tabm", "purpose": 2, "use_film": True},
    {"key": "tabm_mse_no_adapt", "label": "TabM MSE, без адаптеров (no FiLM)",
     "kind": "tabm", "purpose": 0, "use_film": False},
]
PRIMARY_KEY = "tabm_spop"


# ---------------------------------------------------------------------------
def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def nvidia_smi() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True)
        parts = [p.strip() for p in out.stdout.split(",")]
        return {"line": out.stdout.strip(),
                "name": str(parts[0]) if len(parts) else "",
                "mem_total_mb": float(parts[1]) if len(parts) > 1 else None,
                "mem_used_mb": float(parts[2]) if len(parts) > 2 else None,
                "util_pct": float(parts[3]) if len(parts) > 3 else None}
    except Exception:  # noqa: BLE001
        return {"line": "nvidia-smi unavailable"}


def _sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def set_determinism() -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# data / OOF
# ---------------------------------------------------------------------------
def load_and_prep() -> pd.DataFrame:
    d = m.load_events(SF_DS2)                       # band filter + canonical month + net_R
    d = d.reset_index(drop=True)
    d["day_oof"] = d["d_ex"]                        # E1/S1 canonical OOF axis
    assert set(d["seg"].unique()) <= {"train"}, f"E3: bad seg {set(d['seg'].unique())}"
    return d


def oof_blocks(months: np.ndarray) -> list[np.ndarray]:
    uniq = np.unique(np.asarray(months, dtype=str), return_index=False)
    return [np.asarray(b, dtype=str) for b in np.array_split(uniq, FOLDS)]


def to_ns_int64(day_oof: pd.Series) -> np.ndarray:
    """``day_oof`` as nanoseconds int64 (Timestamp.value units).

    pandas 3.0 stores datetime64[us] by default while Timestamp.value is ns;
    the purge cutoff compares in ns (AMEND E3-1 leak-fix). Any other unit
    makes every fold train on post-cutoff (future) rows — the test
    `test_ns_purge_nanosecond_cutoff` pins this exact path.
    """
    return pd.to_datetime(day_oof).astype("datetime64[ns]").astype("int64").to_numpy()


def purge_fit_mask(d_ex_ns: np.ndarray, start: pd.Timestamp, purge_days: int) -> np.ndarray:
    """Past-only training mask: rows strictly before start − purge_days (ns).

    Both sides are nanoseconds int64; `run_config` uses this, so a unit-mismatch
    regression is caught by the ns-purge test instead of silently leaking.
    """
    return d_ex_ns < (start - pd.Timedelta(days=purge_days)).value


def standardize_on(X: np.ndarray, fit_mask: np.ndarray, oof_mask: np.ndarray,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Fit standardization on the fold's training block only, apply to oof."""
    tr = X[fit_mask]
    out_f = np.empty_like(X[fit_mask], dtype=np.float64)
    out_o = np.empty_like(X[oof_mask], dtype=np.float64)
    for j in range(X.shape[1]):
        v = tr[:, j]
        mu = float(np.nanmean(v))
        sd = float(np.nanstd(v))
        if not np.isfinite(sd) or sd <= 1e-12:
            sd = 1.0
        c = (X[fit_mask, j] - mu) / sd
        out_f[:, j] = np.where(np.isfinite(c), np.clip(c, -5.0, 5.0), 0.0)
        c = (X[oof_mask, j] - mu) / sd
        out_o[:, j] = np.where(np.isfinite(c), np.clip(c, -5.0, 5.0), 0.0)
    return out_f, out_o


def fit_cells(fam: np.ndarray, months: np.ndarray, fit_idx: np.ndarray,
              ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """For a fold's training rows: cells (n≥2), month-balanced per-cell weights,
    singleton row indices (MSE fallback for listwise), per-row month weights."""
    fam_f = fam[fit_idx]
    mon_f = months[fit_idx]
    seen: dict[tuple[str, str], list[int]] = {}
    for r in range(len(fit_idx)):
        seen.setdefault((str(fam_f[r]), str(mon_f[r])), []).append(r)
    cells: list[np.ndarray] = []
    keys: list[tuple[str, str]] = []
    for k, idx in seen.items():
        i = np.asarray(idx, dtype=np.int64)
        if len(i) >= en.MIN_CELL_N_LIST:
            cells.append(i)
            keys.append(k)
    in_cell = np.zeros(len(fit_idx), dtype=bool)
    for i in cells:
        in_cell[i] = True
    single = np.where(~in_cell)[0].astype(np.int64)
    from collections import Counter
    cnt = Counter(k[1] for k in keys)
    cell_w = np.array([1.0 / max(cnt[k[1]], 1) for k in keys], dtype=np.float64)
    uniq, inv = np.unique(mon_f, return_inverse=True)
    n = np.bincount(inv)
    row_w = (1.0 / np.maximum(n[inv], 1)).astype(np.float64)
    return cells, cell_w, single, row_w


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def gbdt_fit_predict(cfg, Xf, yf, grp_keys, seed: int, Xo) -> np.ndarray:
    base = dict(verbosity=-1, deterministic=True, force_col_wise=True,
                num_threads=1, seed=int(seed), learning_rate=0.05,
                min_data_in_leaf=8, feature_fraction=1.0, bagging_fraction=1.0)
    if cfg["objective"] == "regression":
        par = dict(base, objective="regression", num_leaves=31)
        dtr = lgb.Dataset(Xf, label=yf)
        gbm = lgb.train(par, dtr, num_boost_round=200)
        return np.asarray(gbm.predict(Xo), dtype=float)
    par = dict(base, objective="lambdarank", lambdarank_truncation_level=8,
               metric="ndcg", num_leaves=15)
    order = sorted(range(len(yf)), key=lambda r: (str(grp_keys[r][0]), str(grp_keys[r][1])))
    Xf_s = Xf[order]
    yf_s = yf[order]
    # lambdarank needs integer relevance grades: within-cell percentile -> 0..4
    rel = np.zeros(len(yf_s), dtype=np.int32)
    for _, it in itertools.groupby(order,
                                   key=lambda r: (str(grp_keys[r][0]), str(grp_keys[r][1]))):
        idx = np.array(list(it), dtype=np.int64)
        rk = pd.Series(yf[idx]).rank(pct=True).to_numpy(float)
        rel[idx] = np.clip(np.round(4.0 * rk), 0, 4).astype(np.int32)
    groups = [int(sum(1 for _ in it))
              for _, it in itertools.groupby(order,
                                            key=lambda r: (str(grp_keys[r][0]), str(grp_keys[r][1])))]
    dtr = lgb.Dataset(Xf_s, label=rel, group=groups)
    gbm = lgb.train(par, dtr, num_boost_round=200)
    return np.asarray(gbm.predict(Xo), dtype=float)


def tabm_fit_predict(cfg, Xf, famf, yf, cells, cell_w, single, row_w,
                     seed: int, epochs: int, device: str) -> any:
    tcfg = en.TabMConfig(purpose_loss=cfg["purpose"], use_film=bool(cfg["use_film"]),
                         epochs=int(epochs), seed=int(seed), device=device,
                         label=cfg["label"])
    return en.train_tabm(Xf, famf, yf, yf, cells, cell_w, row_w, tcfg, single)


def tabm_input(d, fit_mask, oof_mask, cfg):
    """Per-config TabM input: standardized numerics (+ family column if no FiLM)."""
    Xn = d[list(en.MODEL_FEATURES)].astype(float).to_numpy()
    fam = d["family"].map(en.FAM2I).to_numpy(np.int64)
    if cfg["use_film"]:
        Xf, Xo = standardize_on(Xn, fit_mask, oof_mask)
    else:
        Xall = np.column_stack([Xn, fam.astype(float)])
        Xf, Xo = standardize_on(Xall, fit_mask, oof_mask)
    return Xf, Xo, fam[fit_mask], fam[oof_mask]


# ---------------------------------------------------------------------------
def run_config(d, cfg, seeds, epochs, device) -> dict:
    Xn = d[list(en.MODEL_FEATURES)].astype(float).to_numpy()
    fam = d["family"].map(en.FAM2I).to_numpy(np.int64)
    months = pd.to_datetime(d["day_oof"]).dt.to_period("M").astype(str).to_numpy()
    # nanosecond int64 units — pandas 3.0 stores us by default and MUST match
    # Timestamp.value (ns) for the purge cutoff comparison (E3 leak-fix).
    d_ex_ns = to_ns_int64(d["day_oof"])
    dy_all = m.zfam(d, "dyield").to_numpy(float)
    blocks = oof_blocks(months)

    per_seed = np.full((len(seeds), len(d)), np.nan)
    for si, seed in enumerate(seeds):
        score = np.full(len(d), np.nan)
        for b in blocks[1:]:
            start = pd.Timestamp(str(b[0]) + "-01")
            fit_mask = purge_fit_mask(d_ex_ns, start, PURGE_DAYS)
            oof_mask = np.isin(months, b)
            fit_idx = np.where(fit_mask)[0]
            oof_idx = np.where(oof_mask)[0]
            if len(fit_idx) < MIN_FIT or len(oof_idx) == 0:
                continue
            # E1/S1 two-stage target: res = z(net_R) − b1·z(dyield) — learn the
            # dyield-*residual*, never the blind anchor itself.
            y = en.z_group(d["net_R"].iloc[fit_idx].to_numpy(),
                           d["family"].iloc[fit_idx].to_numpy(),
                           d["month"].iloc[fit_idx].to_numpy()).to_numpy(float)
            dy = dy_all[fit_idx]
            b1 = float(np.dot(y, dy) / (np.dot(dy, dy) + 1e-9))
            res = np.nan_to_num(y - b1 * dy, nan=0.0)
            if cfg["kind"] == "gbdt":
                Xf, Xo = Xn[fit_idx], Xn[oof_idx]
                grp = list(zip(d["family"].iloc[fit_idx].astype(str),
                               d["month"].iloc[fit_idx].astype(str)))
                pred = gbdt_fit_predict(cfg, Xf, res, grp, seed, Xo)
            else:
                Xf, Xo, famf, famo = tabm_input(d, fit_mask, oof_mask, cfg)
                cells, cell_w, single, row_w = fit_cells(fam, months, fit_idx)
                model = tabm_fit_predict(cfg, Xf, famf, res, cells, cell_w,
                                         single, row_w, seed, epochs, device)
                pred = en.predict_tabm(model, Xo, famo, device=device)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            pred = np.asarray(pred, dtype=float).reshape(-1)
            score[oof_idx] = pred[:len(oof_idx)]
        per_seed[si] = score
    import warnings as _warnings
    with _warnings.catch_warnings():
        # block-0 rows are all-NaN by design (block 0 skipped, E1 convention);
        # suppress the benign empty-slice warning without changing the arithmetic
        # (ens finite values identical to plain nanmean -> RERUN byte-repro).
        _warnings.simplefilter("ignore", RuntimeWarning)
        ens = np.nanmean(per_seed, axis=0)
    return {"per_seed": per_seed, "ens": ens,
            "n_oof": int(np.isfinite(ens).sum()),
            "ens_sha": _sha(np.nan_to_num(ens, nan=-9.99).astype(np.float32))}


def combine_score(d, score):
    """E1-verbatim judged score: zfam(dyield) + W·z_group(pred_resid) (W=1.0).

    The model only predicts the dyield-residual; the judge sees the combined
    product score, so BK reflects the real book (blind anchor + orthogonal skill)
    and SK is unaffected in rank terms but stays byte-comparable to E1.
    """
    ok = np.isfinite(score)
    sub = d.iloc[np.where(ok)[0]].reset_index(drop=True)
    combo = (m.zfam(sub, "dyield").to_numpy(float)
             + en.z_group(score[ok].astype(float),
                          sub["family"].to_numpy(), sub["month"].to_numpy()).to_numpy(float))
    out = np.full(len(d), np.nan)
    out[ok] = combo
    return out


# ---------------------------------------------------------------------------
# judges
# ---------------------------------------------------------------------------
def judge(d, score, boot_b, placebo_b):
    ok = np.isfinite(score)
    sub = d.iloc[np.where(ok)[0]].reset_index(drop=True)
    sc = score[ok]
    sk = m.sk_stats(sub, sc, boot_b=boot_b, placebo_b=placebo_b,
                    boot_seed=m.BOOT_SEED, placebo_seed=m.PLACEBO_SEED)
    bk = m.bk_stats(sub, sc, boot_b=boot_b, boot_seed=m.BOOT_SEED)
    return sub, sk, bk


def fold_sign(d, score, months, blocks):
    """SK point per OOF block (partial_rank_ic is rank-invariant — raw score ok)."""
    out = []
    for b in blocks[1:]:
        fm = np.isin(months, b) & np.isfinite(score)
        sub = d.iloc[np.where(fm)[0]].reset_index(drop=True)
        if len(sub) < 6:
            continue
        out.append(float(m.partial_rank_ic(sub, score[fm])))
    return out


def placebo_p(sub, score, b=PLACEBO_B):
    """Empirical placebo p = (count(null ≥ point)+1)/(B+1), within-cell perm."""
    rng = np.random.RandomState(m.PLACEBO_SEED)
    point = m.partial_rank_ic(sub, score)
    r = sub.assign(_s=np.asarray(score, float))
    null = []
    for _ in range(b):
        perm = r.groupby(["family", "month"])["_s"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        null.append(m.partial_rank_ic(r, perm.to_numpy()))
    null = np.array(null)
    return float(point), float((np.sum(null >= point) + 1.0) / (b + 1.0))


def bh_fdr(pvals: dict[str, float], q=FDR_Q) -> dict[str, dict]:
    """Benjamini–Hochberg step-down q-values (monotone): q(i)=min(p(j)*M/j for j>=i)."""
    ks = list(pvals)
    vals = np.array([pvals[k] for k in ks], dtype=float)
    m_ = len(ks)
    order = np.argsort(vals)
    # step-down from the largest: q(M)=p(M); q(i)=min(p(i)*M/(i+1), q(i+1))
    qs = np.full(m_, 1.0)
    running = 1.0
    for rank in range(m_ - 1, -1, -1):
        running = min(running, vals[order[rank]] * m_ / (rank + 1))
        qs[order[rank]] = running
    return {k: {"p": float(pvals[k]), "q_bh": float(qs[i])} for i, k in enumerate(ks)}


def predicted_vs_realized(d, sk_point, bk_delta):
    curve = m.skill_money_curve(d)
    rows = curve["rows"]
    best = min(rows, key=lambda r: abs(float(r["pred_ic"]) - sk_point))
    predicted = float(best["dtrain"])
    return {"curve_row": best, "predicted_d_book": predicted,
            "realized_d_book": bk_delta, "diff": round(float(bk_delta - predicted), 3),
            "signal": bool(abs(bk_delta - predicted) > 0.25),
            "base_train": curve["base_anchor"]["train"]}


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def render_md(out: dict) -> str:
    d = out["metrics"]
    R = d["results"]
    L = ["# E3 — FoundryNet Stage B/C (GBDT/TabM, без panel/каналов) (EVENT-FOUNDRY, T-20261215-46)\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`, канон"
             + (" (RERUN)" if out.get("rerun") else "") + f", smoke={d['params']['smoke']}")
    L.append(f"- данные: sf_ds2 `{d['data']['n_events']}` train band (M1a "
             f"{d['data']['family'].get('M1a')} / M1b {d['data']['family'].get('M1b')}), "
             f"secids {d['data']['n_secid']}, месяцев {d['data']['n_months']} "
             f"({d['data']['month_range'][0]}…{d['data']['month_range'][1]}); "
             f"OOF-событий {d['data']['n_oof']} (блок 0 исключён, E1 convention)")
    L.append(f"- X = {len(en.PIT_FEATURES)} PIT-фич sf_ds2 + family; dyield/forward-колонки "
             f"исключены (tests); кросс-источникового матчинга нет → PIT-дисциплина "
             f"satisfied by construction (E2-трекер N/A)")
    L.append(f"- конфиги (5 сидов {d['params']['seeds_list']} × CPCV-6, purge {d['params']['purge']}д, "
             f"{d['params']['epochs']} эпох TabM, гиперпараметры §2.6):")
    for c in R:
        L.append(f"  - **{c['key']}** — {c['label']}: SK **{c['sk']['point']:.4f}** "
                 f"CI {[round(x,4) for x in c['sk']['ci95']]}, LB>0 {c['sk']['ci_lb_gt_0']}, "
                 f"placebo {c['sk']['placebo']['real']:.4f} ≥ q99 {c['sk']['placebo']['q99']:.4f} "
                 f"({c['sk']['placebo']['pass_q99']}), p {c['p']:.3f} q_bh {c['q_bh']:.3f}, "
                 f"клеток {c['sk']['n_cells']}/{c['sk']['n_months']} мес, "
                 f"знак по фолдам {c['n_pos_folds']}/{c['n_folds']}, "
                 f"**BK Δ {c['bk']['delta']}** (CI {c['bk']['ci95']}, LB>0 {c['bk']['ci_lb_gt_0']}, "
                 f"blind {c['bk']['blind_mean']} → model {c['bk']['model_mean']})")
    L.append(f"\n## Вердикт\n- **{d['verdict_txt']}**")
    L.append(f"- первичный конфиг `{d['primary_key']}`: SK point "
             f"{next(c['sk']['point'] for c in R if c['key']==d['primary_key']):.4f}")
    L.append(f"- kill rule: ни один конфиг SK point ≥ {KILL_SK} → ветка FoundryNet закрыта "
             f"(продукт = X5); SK PASS (point ≥ {SK_GATE} ∧ LB>0 ∧ placebo ≥ q99 ∧ знак "
             f"≥2/3 фолдов) → E4")
    cal = d["calibration"]
    L.append(f"\n## Калибровка прогноз-Δ (primary `{d['primary_key']}`)\n"
             f"- measured SK {cal['sk_point']:.4f} → кривая §0.3 "
             f"(pred_ic {cal['curve_row']['pred_ic']}, lam {cal['curve_row']['lam']}): "
             f"predicted Δ книги **{cal['predicted_d_book']:+.3f}** %/мес vs realized "
             f"(BK) **{cal['realized_d_book']:+.3f}** → diff {cal['diff']:+.3f} "
             f"({'СИГНАЛ > ±0.25!' if cal['signal'] else 'ok ≤ ±0.25'})")
    fdr = d["fdr"]
    L.append(f"\n## Множественность (BH FDR q ≤ {fdr['q']}, {fdr['n']} конфигов)\n"
             f"- rejected: {fdr['rejected']}"
             + "; ".join(f"  {k} p {v['p']:.3f} q {v['q_bh']:.3f}" for k, v in fdr["items"].items()))
    L.append(f"\n## Детерминизм\n- witness ens sha256 (первичный) "
             f"{d['witness'].get('ens_sha_primary', '')[:16]}; payload canon "
             f"{d['witness']['payload_canon']}; rerun {d['witness']['payload_rerun']}; "
             f"identical {d['witness']['identical']}")
    g = out.get("gpu_end", {})
    L.append(f"\n## GPU\n- {g.get('name','')} mem-now {g.get('mem_used_mb')} MB total {g.get('mem_total_mb')}")
    L.append(f"- TabM: bf16 AMP, deterministic algorithms on, peak {d['gpu']['peak_mb']} MB, "
             f"elapsed {d['gpu']['elapsed_s']} s; GBDT: CPU (табличный fit < 5 мин, детерминизм)")
    return "\n".join(L) + "\n"


def finalize(out: dict, oler_j: Path, oler_md: Path, canon_payload: str | None) -> dict:
    import copy as _copy
    _hashme = _copy.deepcopy(out)
    for k in HASH_EXCLUDE:
        _hashme.pop(k, None)
    _gpu = _hashme.get("metrics", {}).get("gpu", {})
    _gpu.pop("elapsed_s", None)
    _gpu.pop("peak_mb", None)
    payload = hashlib.sha256(json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                                        default=str).encode("utf-8")).hexdigest()
    out["payload_sha256"] = payload
    out.setdefault("metrics", {}).setdefault("witness", {}).update(
        {"payload_canon": canon_payload or payload, "payload_rerun": payload,
         "identical": canon_payload is not None and canon_payload == payload})
    oler_j.parent.mkdir(parents=True, exist_ok=True)
    oler_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    oler_md.write_text(render_md(out), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E3 FoundryNet B/C GBDT/TabM (T-20261215-46)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    args = ap.parse_args(argv)

    smoke = args.smoke
    device = args.device
    if not smoke and device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("E3: CUDA unavailable — fail-fast (RULES §6).")
    seeds = SMOKE_SEEDS if smoke else SEEDS
    boot_b = SMOKE_BOOT if smoke else BOOT_B
    placebo_b = SMOKE_PLACEBO if smoke else PLACEBO_B
    epochs = args.epochs if args.epochs is not None else (SMOKE_EPOCHS if smoke else FULL_EPOCHS)
    set_determinism()

    t0 = time.time()
    gpu_start = nvidia_smi()
    d = load_and_prep()
    months = pd.to_datetime(d["day_oof"]).dt.to_period("M").astype(str).to_numpy()
    blocks = oof_blocks(months)

    results = []
    for cfg in CONFIGS:
        rc = run_config(d, cfg, seeds, epochs, device)
        combo = combine_score(d, rc["ens"])
        _, sk, bk = judge(d, combo, boot_b, placebo_b)
        sub = d.iloc[np.where(np.isfinite(combo))[0]].reset_index(drop=True)
        fs = fold_sign(d, combo, months, blocks)
        _, p = placebo_p(sub, combo[np.isfinite(combo)])
        n_pos = int(sum(1 for v in fs if v > 0))
        needed = int(np.ceil(2 / 3 * len(fs))) if fs else 0
        pass_sk = bool(sk["point"] >= SK_GATE and sk["ci_lb_gt_0"]
                       and sk["placebo"]["pass_q99"] and n_pos >= needed)
        results.append({
            "key": cfg["key"], "label": cfg["label"],
            "sk": sk, "bk": bk,
            "ens_sha": rc["ens_sha"], "n_oof": rc["n_oof"],
            "p": round(p, 4), "fold_sk": [round(v, 4) for v in fs],
            "n_pos_folds": n_pos, "n_folds": len(fs),
            "sign_ge_2_3": bool(n_pos >= needed), "pass_sk": pass_sk,
        })
        print(f"[E3] {cfg['key']}: SK {sk['point']:.4f} CI {[round(x,4) for x in sk['ci95']]} "
              f"placebo q99 {sk['placebo']['q99']:.4f} p {p:.3f} folds {n_pos}/{len(fs)} "
              f"BK {bk['delta']} ({rc['n_oof']} oof) [{round(time.time()-t0,1)}s]")

    fdr_items = bh_fdr({c["key"]: c["p"] for c in results})
    rejected = sorted(k for k, v in fdr_items.items() if v["q_bh"] <= FDR_Q)
    for c in results:
        c["q_bh"] = float(fdr_items[c["key"]]["q_bh"])

    primary = next(c for c in results if c["key"] == PRIMARY_KEY)
    any_pass = any(c["pass_sk"] for c in results)
    max_sk = max(c["sk"]["point"] for c in results)
    if any_pass:
        verdict_txt = "PASS — есть конфиг со SK PASS (§4) → E4 (ансамбль + allocator v2)"
        verdict_code = "pass"
    elif max_sk < KILL_SK:
        verdict_txt = (f"FAIL/kill — ни один конфиг не достиг SK point ≥ {KILL_SK}; "
                       f"ветка FoundryNet (GBDT/TabM) закрыта, продукт = X5")
        verdict_code = "kill"
    else:
        verdict_txt = (f"weak — max SK point {max_sk:.3f} ∈ [{KILL_SK}, {SK_GATE}); не kill и не PASS; "
                       f"решение владельцу (резерв E6 / E4)")
        verdict_code = "weak"

    cal = predicted_vs_realized(d, primary["sk"]["point"], primary["bk"]["delta"])

    peak_mb = round(float(torch.cuda.max_memory_allocated()) / 1e6, 1) if torch.cuda.is_available() else 0.0
    gpu_end = nvidia_smi()
    results_out = [{
        "key": c["key"], "label": c["label"], "sk": c["sk"], "bk": c["bk"],
        "ens_sha": c["ens_sha"], "n_oof": c["n_oof"], "p": c["p"],
        "q_bh": c["q_bh"], "fold_sk": c["fold_sk"], "n_pos_folds": c["n_pos_folds"],
        "n_folds": c["n_folds"], "sign_ge_2_3": c["sign_ge_2_3"], "pass_sk": c["pass_sk"],
    } for c in results]

    out = {
        "wave": "E3", "pre_reg": "T-20261215-46", "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "rerun": bool(args.rerun), "gpu_start": gpu_start, "gpu_end": gpu_end,
        "elapsed_s": round(time.time() - t0, 1),
        "metrics": {
            "results": results_out, "verdict_code": verdict_code, "verdict_txt": verdict_txt,
            "primary_key": PRIMARY_KEY,
            "calibration": {**cal, "sk_point": round(float(primary["sk"]["point"]), 4)},
            "fdr": {"q": FDR_Q, "n": len(results), "rejected": rejected,
                    "items": {k: {"p": fdr_items[k]["p"], "q_bh": fdr_items[k]["q_bh"]}
                              for k in fdr_items}},
            "witness": {"ens_sha_primary": primary["ens_sha"]},
            "data": {"n_events": int(len(d)),
                     "family": d["family"].value_counts().to_dict(),
                     "n_secid": int(d["secid"].nunique()),
                     "n_months": int(d["month"].nunique()),
                     "month_range": [str(d["day_oof"].min()), str(d["day_oof"].max())],
                     "n_oof": int(primary["n_oof"])},
            "params": {"smoke": smoke, "epochs": epochs, "seeds_list": list(seeds),
                       "boot_b": boot_b, "placebo_b": placebo_b, "purge": PURGE_DAYS,
                       "folds": FOLDS, "min_fit": MIN_FIT, "sk_gate": SK_GATE,
                       "kill_sk": KILL_SK, "device": device, "primary": PRIMARY_KEY},
            "gpu": {"peak_mb": peak_mb, "elapsed_s": round(time.time() - t0, 1),
                    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                    "torch": torch.__version__, "deterministic_algorithms": "on"},
        },
    }

    if smoke:
        out_dir = ROOT / ".tmp"
        out_dir.mkdir(exist_ok=True)
        out = finalize(out, out_dir / "ef-e3-20261217-smoke.json",
                       out_dir / "ef-e3-20261217-smoke.md", canon_payload=None)
        print(json.dumps({"smoke": True, "verdict": verdict_code,
                          "primary_sk": primary["sk"]["point"],
                          "max_sk": max_sk, "payload_sha256": out["payload_sha256"]},
                         default=str))
        return 0

    canon_payload = canon_payload_loader() if args.rerun else None
    out = finalize(out, OUT_J_RERUN if args.rerun else OUT_J,
                   OUT_MD_RERUN if args.rerun else OUT_MD, canon_payload)
    print(json.dumps({
        "verdict": verdict_code, "primary_sk": primary["sk"]["point"],
        "primary_ci": primary["sk"]["ci95"],
        "primary_placebo_q99": primary["sk"]["placebo"]["q99"],
        "max_sk": round(float(max_sk), 4), "bk_delta_primary": primary["bk"]["delta"],
        "calibration_diff": cal["diff"], "rejected_fdr": rejected,
        "payload_sha256": out["payload_sha256"],
        "determinism_identical": out["metrics"]["witness"]["identical"],
        "elapsed_s": out["elapsed_s"],
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT_J_RERUN if args.rerun else OUT_J}"
          f"\nwrote {OUT_MD_RERUN if args.rerun else OUT_MD}")
    return 0


def canon_payload_loader():
    if OUT_J.exists():
        try:
            return json.loads(OUT_J.read_text(encoding="utf-8")).get("payload_sha256")
        except Exception:  # noqa: BLE001
            return None
    return None


if __name__ == "__main__":
    raise SystemExit(main())
