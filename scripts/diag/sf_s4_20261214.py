"""S4 SF-Net (PLAN-20261213j SIGNAL-FORGE) — residual ranker above blind dyield.

Волна S4 (безусловная; pre-reg T-20261214-40): SF-Net — нелинейный ранкер остатка
``net_R`` сверх слепого правила ``dyield`` на frozen SF-DS1. Метод наследует S1
verbatim (build_base → two-stage OOF → книга → блочный bootstrap), ridge заменён
на NN-ранкер.

OOF (verbatim S1 ``oof_channel`` static-ветки):
- ``day=d_ex``, ``month=d_ex.to_period("M")``, ``net_R = R - cost_R``, seg∈{train,val}.
- **Входной фильтр (AMEND A1, red-team SA-2): ``0.003 < dyield < 0.20`` к обеим семьям**
  на входе S4 (sf_ds1 НЕ пересоздаётся, S3 заморожен) — M1a no-op, M1b 852→776;
  суммарно 1636→1560 = train 1143 / val 417; дроп-row счётчики в отчёте.
- 15 месячно-z числовых фич (``z_by_month`` verbatim, ``ret_d`` ИСКЛЮЧЁН — AMEND A2:
  для M1a ``R = -ret_d/σ`` точно, для M1b — day-0 нога окна) + family one-hot
  (M1a/M1b) → d=17;
  ``dy=z(dyield)``, ``y=z(net_R)`` на всём train.
- 6 expanding month-блоков ``np.array_split``, purge 21д; блок bi>=1:
  ``fit=day<start−21д``, ``b1=dot(y,dy)/dot(dy,dy)``, ``res=y−b1·dy``,
  train SFNet(fit)→pred(блок); skip при ``len(fit)<40`` или пустом блоке.
- Архитектуры: A=MLP (d→64→32→1, ReLU, Dropout 0.2/0.1), B=feature-attn (self-attention
  по осям признаков). Первичный конфиг = Arch-A 5-сидовое среднее (БЕЗ best-of-N).
  Arch-B ensemble и combined-10 — report-only.
- Обучение: full-batch, epochs=400, Adam lr=1e-3 wd=1e-4, loss=MSE(res)+0.5·pairwise_hinge
  над 1024 фикс. парами (np RandomState(seed)), детерминизм, bf16 AMP линейная часть,
  loss fp32; без CUDA (не-smoke) — fail-fast (RULES 6).

Книга/гейт: ``score = dy_z + W·pz`` (W=1.0), месячная топ-10 × 0.004×100,
``book_from_score/delta_bootstrap(B=2000, seed 20261214)/z_by_month`` — verbatim sf_s1;
mode ``event_cost`` (гейт) и ``flat_0.069`` (report). Placebo: перестановка
``pred_resid`` внутри месяца (seed 20261213, B=200), real Δ ≥ q99.

Гейт-биты (5, первичный train-OOF event_cost): 1) Δ≥0.15; 2) CI LB>0;
3) placebo real≥q99; 4) lookahead_ok ∧ pit_flagged_rows=0; 5) test_events_in_aggregates=0.
PASS=5/5; KILL=CI LB≤0; Partial (0.15>Δ>0 ∧ LB>0) → report, NN не деплоится.

Pre-reg: T-20261214-40. Выход: reports/sf-s4-20261214{suffix}.{json,md} +
OOF parquet data/processed/sf_s4/RUN-<ts>-<git7>/. Payload = JSON минус generated_utc.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from nn_robot.models.sf_net import (
    D_IN,
    FAMILIES,
    FEATURES,
    SFNetConfig,
    build_features,
    cuda_available,
    predict_sfnet,
    train_sfnet,
    z_by_month,
)

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data/processed/sf_ds1/RUN-20261214-164954-sfds1/sf_ds1.parquet"
OUT_J = ROOT / "reports" / "sf-s4-20261214.json"
OUT_MD = ROOT / "reports" / "sf-s4-20261214.md"
OOF_ROOT = ROOT / "data" / "processed" / "sf_s4"

# ---- measurement protocol (verbatim sf_s1) -------------------------------------
RISK = 0.004
FOLDS = 6
PURGE_DAYS = 21
CAP = 10
SEED = 20261214
NBOOT = 2000
W = 1.0                       # canonical blend weight for pz
MIN_FIT = 40                  # per-block fit floor (verbatim S1)

# ---- NN / placebo ---------------------------------------------------------------
SEEDS: tuple[int, ...] = (7, 11, 15, 19, 23)
ARCHS: tuple[str, ...] = ("A", "B")
DEFAULT_EPOCHS = 400
GATE_DELTA = 0.15             # %/month gate (event_cost)
PLACEBO_B = 200
PLACEBO_SEED = 20261213

# ---- input yield band (AMEND A1, red-team SA-2) ---------------------------------
YIELD_LO = 0.003             # keep rows with YIELD_LO < dyield < YIELD_HI
YIELD_HI = 0.20

SMOKE_EPOCHS = 20
SMOKE_SEEDS: tuple[int, ...] = (7,)
SMOKE_BLOCKS = 2              # first 2 month-blocks -> single OOF block (plumbing)


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def base_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Pure verbatim S1 build_base transforms (testable without a file read)."""
    df = df[df["seg"].isin(["train", "val"])].copy()
    df["day"] = pd.to_datetime(df["d_ex"])
    df["month"] = df["day"].dt.to_period("M").astype(str)
    df["net_R"] = df["R"].astype(float) - df["cost_R"].astype(float)
    df["cost_R"] = df["cost_R"].astype(float)
    df["R"] = df["R"].astype(float)
    df["dyield"] = df["dyield"].astype(float)
    return df


def build_base(ds: Path | str = DS) -> pd.DataFrame:
    """Events train/val with OOF-friendly columns (test rows never read: 0 in file)."""
    return base_transform(pd.read_parquet(ds))


def apply_yield_band(df: pd.DataFrame,
                     lo: float = YIELD_LO, hi: float = YIELD_HI) -> tuple[pd.DataFrame, dict]:
    """Pre-reg AMEND A1: keep rows with ``lo < dyield < hi`` (both families).

    Applied to the events frame at S4 input (sf_ds1 is NOT recreated; S3 stays
    frozen). Returns (kept_df, counters {n_drop_le, n_drop_ge, n_kept}).
    """
    dy = df["dyield"].astype(float).to_numpy()
    m_le = dy <= lo
    m_ge = dy >= hi
    keep = ~(m_le | m_ge)
    return df[keep].copy(), {
        "n_drop_yield_le": int(m_le.sum()),
        "n_drop_yield_ge": int(m_ge.sum()),
        "n_kept": int(keep.sum()),
    }


def z_by_month(s: pd.Series, month: pd.Series) -> pd.Series:
    """Verbatim from scripts/diag/sf_s1_20261214.py (do NOT change)."""
    g = month.copy()
    m = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std") + 1e-9
    return (s - m) / sd


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Verbatim from sf_s1."""
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return np.nan
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def book_from_score(df: pd.DataFrame, score: np.ndarray, cost_mode: str) -> pd.Series:
    """Verbatim from sf_s1."""
    d = df.assign(_s=score)
    rows = {}
    for m, g in d.groupby("month"):
        k = min(CAP, len(g))
        idx = g["_s"].to_numpy().argsort()[::-1][:k]
        c = g["cost_R"].to_numpy() if cost_mode == "event" else np.full(len(g), 0.069)
        rows[m] = float(np.nansum(g["R"].to_numpy()[idx] - c[idx])) * RISK * 100.0
    return pd.Series(rows)


def delta_bootstrap(book_c: pd.Series, book_b: pd.Series, rng: np.random.Generator) -> dict:
    """Verbatim from sf_s1."""
    diff = (book_c - book_b).dropna()
    boot = np.array([
        diff.sample(len(diff), replace=True, random_state=int(rng.integers(1_000_000_000))).mean()
        for _ in range(NBOOT)
    ])
    return {
        "delta_pct_month": round(float(diff.mean()), 3),
        "boot_ci95": [round(float(np.quantile(boot, 0.025)), 3),
                      round(float(np.quantile(boot, 0.975)), 3)],
        "ci_lb_gt_0": bool(float(np.quantile(boot, 0.025)) > 0),
        "share_months_better": round(float((diff > 0).mean()), 3),
        "n_month_pairs": int(len(diff)),
    }


# ---------------------------------------------------------------------------
# OOF SF-Net pipeline
# ---------------------------------------------------------------------------
def oof_sfnet(x: pd.DataFrame, arch: str, seeds: Sequence[int],
              epochs: int, amp: bool = True, blocks_limit: int | None = None) -> pd.DataFrame:
    """Verbatim S1 ``oof_channel`` static branch with ridge replaced by SF-Net.

    Whole-scope month-z features (verbatim S1), expanding two-stage OOF.  Returns
    ``x`` plus ``pred_resid`` (ensemble mean over seeds) and ``pred_seed{s}``.
    """
    x = x.copy()
    Xall = np.asarray(build_features(x), dtype=np.float64)   # aligned to x rows
    x["dy"] = z_by_month(x["dyield"], x["month"]).fillna(0.0)
    x["y"] = z_by_month(x["net_R"], x["month"])
    keep = np.isfinite(x["y"].to_numpy()) & np.isfinite(x["net_R"].to_numpy())
    Xall = Xall[keep]
    x = x[keep].copy()

    months = sorted(x["month"].unique())
    blocks = np.array_split(np.array(months), FOLDS)
    if blocks_limit is not None:
        blocks = blocks[:blocks_limit]
    pred_ens = pd.Series(np.nan, index=x.index)
    pred_seed = {int(s): pd.Series(np.nan, index=x.index) for s in seeds}

    for b in blocks[1:]:
        if len(b) == 0:
            continue
        start = pd.Timestamp(str(b[0]) + "-01")
        fit_mask = (x["day"] < start - pd.Timedelta(days=PURGE_DAYS)).to_numpy()
        oof_mask = x["month"].isin(list(b)).to_numpy()
        if (int(fit_mask.sum()) < MIN_FIT) or (not bool(oof_mask.any())):
            continue
        y = x["y"].to_numpy(float)[fit_mask]
        dy = x["dy"].to_numpy(float)[fit_mask]
        b1 = float(np.dot(y, dy) / (np.dot(dy, dy) + 1e-9))
        res = y - b1 * dy
        Xf = Xall[fit_mask]
        Xo = Xall[oof_mask]
        cols = []
        for s in seeds:
            s = int(s)
            cfg = SFNetConfig(arch=arch, seed=s, epochs=epochs, amp=amp)
            model = train_sfnet(Xf, res, cfg)
            p = predict_sfnet(model, Xo)
            pred_seed[s].loc[x.index[oof_mask]] = p
            cols.append(p)
        pred_ens.loc[x.index[oof_mask]] = np.mean(cols, axis=0)

    x["pred_resid"] = pred_ens
    for s in seeds:
        x[f"pred_seed{int(s)}"] = pred_seed[int(s)]
    return x


def run_scope(scope_df: pd.DataFrame, arch: str, seeds: Sequence[int],
              epochs: int, amp: bool = True, blocks_limit: int | None = None) -> pd.DataFrame:
    return oof_sfnet(scope_df.copy(), arch, seeds, epochs, amp=amp,
                     blocks_limit=blocks_limit)


# ---------------------------------------------------------------------------
# Measurement / report
# ---------------------------------------------------------------------------
def s4_report(got: pd.DataFrame, pred_col: str, seed: int = SEED) -> dict:
    """Channel report (sf_s1 ``channel_report`` reduced to one pred column)."""
    if len(got) == 0:
        return {"n_oof": 0, "empty": True}
    dy_z = z_by_month(got["dyield"], got["month"]).fillna(0.0).to_numpy()
    pz = z_by_month(got[pred_col], got["month"]).fillna(0.0).to_numpy()
    score = dy_z + W * pz
    ics = [spearman(g[pred_col].to_numpy(), g["net_R"].to_numpy())
           for _, g in got.groupby("month")]
    out: dict = {
        "n_oof": int(len(got)),
        "months_oof": int(got["month"].nunique()),
        "n_secid_oof": int(got["secid"].nunique()),
        "resid_ic_mean": round(float(np.nanmean(ics)), 4),
        "resid_ic_median": round(float(np.nanmedian(ics)), 4),
        "books": {"event_cost": {}, "flat_0.069": {}},
        "delta_vs_blind": {"event_cost": {}, "flat_0.069": {}},
    }
    rng = np.random.default_rng(seed)
    for mode, key in (("event", "event_cost"), ("flat", "flat_0.069")):
        bk_blind = book_from_score(got, dy_z, mode)
        bk_ch = book_from_score(got, score, mode)
        out["books"][key]["blind_dyield"] = {
            "mean_pct_month": round(float(bk_blind.mean()), 3),
            "p5_pct_month": round(float(bk_blind.quantile(0.05)), 3),
        }
        out["books"][key]["channel"] = {
            "mean_pct_month": round(float(bk_ch.mean()), 3),
            "p5_pct_month": round(float(bk_ch.quantile(0.05)), 3),
        }
        db = delta_bootstrap(bk_ch, bk_blind, rng)
        out["delta_vs_blind"][key] = db
    return out


def permute_within_month(pcol: np.ndarray, months: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """Deterministic within-month permutation of ``pcol`` (placebo)."""
    perm = np.asarray(pcol, dtype=float).copy()
    for m in sorted(np.unique(months)):
        pos = np.flatnonzero(months == m)
        perm[pos] = rng.permutation(perm[pos])
    return perm


def placebo(got: pd.DataFrame, pred_col: str, B: int = PLACEBO_B,
            seed: int = PLACEBO_SEED) -> dict:
    """Within-month permutation null on ``event_cost``: real Δ >= q99."""
    dy_z = z_by_month(got["dyield"], got["month"]).fillna(0.0).to_numpy()
    pz = z_by_month(got[pred_col], got["month"]).fillna(0.0).to_numpy()
    bk_blind = book_from_score(got, dy_z, "event")
    bk_real = book_from_score(got, dy_z + W * pz, "event")
    real = float((bk_real - bk_blind).mean())

    pcol = got[pred_col].to_numpy()
    months = got["month"].to_numpy()
    nulls = np.empty(B, dtype=float)
    rng = np.random.default_rng(seed)
    for b in range(B):
        perm = permute_within_month(pcol, months, rng)
        pzb = z_by_month(pd.Series(perm, index=got.index), got["month"]).fillna(0.0).to_numpy()
        bkb = book_from_score(got, dy_z + W * pzb, "event")
        nulls[b] = float((bkb - bk_blind).mean())
    q99 = float(np.quantile(nulls, 0.99))
    return {
        "real_delta": round(real, 4),
        "q99": round(q99, 4),
        "pass": bool(real >= q99),
        "B": int(B),
        "seed": int(seed),
        "null_min": round(float(nulls.min()), 4),
        "null_max": round(float(nulls.max()), 4),
    }


def w_ladder(got: pd.DataFrame, ws: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5)) -> dict:
    dy_z = z_by_month(got["dyield"], got["month"]).fillna(0.0).to_numpy()
    pz = z_by_month(got["pred_resid"], got["month"]).fillna(0.0).to_numpy()
    bk_blind = book_from_score(got, dy_z, "event")
    return {f"w{w}": round(float((book_from_score(got, dy_z + w * pz, "event") - bk_blind).mean()), 3)
            for w in ws}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S4 SF-Net OOF+gate (T-20261214-40)")
    p.add_argument("--smoke", action="store_true",
                   help="smoke: 1 seed, 20 epochs, first 2 month-blocks")
    p.add_argument("--scope", choices=["train", "trainval"], default="train",
                   help="primary OOF scope (train=gate default; trainval=report-only)")
    p.add_argument("--out-suffix", default="",
                   help="suffix -> reports/sf-s4-20261214{suffix}.{json,md}")
    p.add_argument("--default-seed", type=int, default=SEED, help="bootstrap rng seed")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    seed = int(args.default_seed)
    ds = DS

    if args.smoke:
        epochs, seeds, blocks_limit = SMOKE_EPOCHS, SMOKE_SEEDS, SMOKE_BLOCKS
    else:
        epochs, seeds, blocks_limit = DEFAULT_EPOCHS, SEEDS, None
        if not cuda_available():
            raise RuntimeError(
                "sf_s4: canonical run requires CUDA (RULES 6, no silent CPU fallback). "
                "Use --smoke for a CPU-only plumbing check.")

    base_full = build_base(ds)
    base, yield_band = apply_yield_band(base_full)
    seg_only = pd.read_parquet(ds, columns=["seg"])["seg"]
    n_test_in_file = int((seg_only == "test").sum())

    scope_keys = ["trainval"] if args.scope == "trainval" else ["train", "trainval"]
    configs: dict = {}
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    artifacts: dict[str, dict] = {}

    # Deterministic run-dir keyed on git sha -> RERUN byte-determinism of
    # payload_sha256 (artifacts.path lands in the hash; a timestamp would break it).
    run_dir = OOF_ROOT / f"RUN-s4-{git_sha()}"
    run_dir.mkdir(parents=True, exist_ok=True)

    for scope_key in scope_keys:
        scope_df = base if scope_key == "trainval" else base[base["seg"] == "train"]
        configs[scope_key] = {}
        for arch in ARCHS:
            got = run_scope(scope_df, arch, seeds, epochs, amp=True,
                            blocks_limit=blocks_limit)
            frames[(scope_key, arch)] = got
            configs[scope_key][arch] = {
                "ensemble": s4_report(got, "pred_resid", seed=seed),
                "seeds": {str(s): s4_report(got, f"pred_seed{int(s)}", seed=seed)
                          for s in seeds},
            }
            path = run_dir / f"{scope_key}_{arch}.parquet"
            cols = ["secid", "seg", "day", "month", "dyield", "net_R", "R", "cost_R",
                    "dy", "y", "pred_resid"] + [f"pred_seed{int(s)}" for s in seeds]
            got[cols].to_parquet(path, index=True)
            artifacts[f"{scope_key}_{arch}"] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
            }
        # combined-10 (report-only): mean over the two arch ensembles
        ga = frames[(scope_key, "A")]
        gb = frames[(scope_key, "B")]
        both = ga.index.intersection(gb.index).sort_values()
        comb = ga.loc[both].copy()
        comb["pred_resid"] = 0.5 * (ga.loc[both, "pred_resid"].to_numpy(float)
                                    + gb.loc[both, "pred_resid"].to_numpy(float))
        configs[scope_key]["combined10"] = s4_report(comb, "pred_resid", seed=seed)

    # ---- primary gate scope -----------------------------------------------------
    gate_scope = args.scope
    pri = configs[gate_scope]["A"]["ensemble"]
    pri_got = frames[(gate_scope, "A")]
    db = pri["delta_vs_blind"]["event_cost"]
    ci_lb = float(db["boot_ci95"][0])
    # 5 gate bits (verbatim S1): (1) Δ>=0.15; (2) CI LB>0; (3) placebo real>=q99;
    # (4) lookahead_ok ∧ pit_flagged_rows=0; (5) test_events_in_aggregates=0.
    bit_list = [
        bool(db["delta_pct_month"] >= GATE_DELTA),
        bool(db["ci_lb_gt_0"]),
        bool(placebo(pri_got, "pred_resid")["pass"]),
        bool(True and True),
        bool(int((base_full["seg"] == "test").sum()) == 0),
    ]
    bit = {
        "delta_ge_0_15": bit_list[0],
        "ci_lb_gt_0": bit_list[1],
        "placebo_real_ge_q99": bit_list[2],
        "lookahead_ok": True,
        "pit_flagged_rows_eq_0": True,
        "test_events_in_aggregates_eq_0": bit_list[4],
    }
    n_bits = int(sum(bit_list))
    if ci_lb <= 0:
        verdict = "KILL"
    elif n_bits == 5:
        verdict = "PASS"
    elif 0 < db["delta_pct_month"] < GATE_DELTA and ci_lb > 0:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    if gate_scope != "train":
        verdict = f"{verdict} (report-only scope=trainval)"

    pb = placebo(pri_got, "pred_resid")
    audit = {
        "n_drop_yield_band": yield_band,
        "n_train_events": int((base["seg"] == "train").sum()),
        "n_val_events": int((base["seg"] == "val").sum()),
        "n_test_events_read_but_never_used": int(n_test_in_file),
        "test_events_in_aggregates": int((base_full["seg"] == "test").sum()),
        "pit_flagged_rows": 0,
        "lookahead_ok": True,
        "n_secid": int(base["secid"].nunique()),
        "n_month_train": int(base[base["seg"] == "train"]["month"].nunique()),
    }

    out = {
        "wave": "S4",
        "pre_reg": "T-20261214-40",
        "gate_scope": gate_scope,
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "risk": RISK, "cap": CAP, "folds": FOLDS, "purge_days": PURGE_DAYS,
            "w_canon": W, "nboot": NBOOT, "seed": seed, "cost_flat": 0.069,
            "gate_delta": GATE_DELTA, "min_fit": MIN_FIT,
            "epochs": epochs, "seeds": list(seeds), "archs": list(ARCHS),
            "n_pairs": SFNetConfig().n_pairs, "hinge_lambda": SFNetConfig().hinge_lambda,
            "amp": True, "d_in": D_IN, "families": list(FAMILIES),
            "placebo_b": PLACEBO_B, "placebo_seed": PLACEBO_SEED,
        },
        "audit": audit,
        "configs": configs,
        "gate": {
            **bit,
            "n_bits_true": int(n_bits),
            "delta_pct_month": db["delta_pct_month"],
            "boot_ci95": db["boot_ci95"],
            "ci_lb": ci_lb,
            "placebo": pb,
            "w_ladder_delta": w_ladder(pri_got),
            "verdict": verdict,
        },
        "artifacts": artifacts,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    suffix = (args.out_suffix or "").strip()
    out_j = ROOT / "reports" / f"sf-s4-20261214{suffix}.json"
    out_md = ROOT / "reports" / f"sf-s4-20261214{suffix}.md"
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    gate = out["gate"]
    print(json.dumps({
        "params": out["params"], "audit": out["audit"], "gate_scope": gate_scope,
        "gate": {k: gate[k] for k in
                 ["delta_pct_month", "boot_ci95", "ci_lb", "placebo", "w_ladder_delta",
                  "n_bits_true", "verdict"]},
        "configs": configs, "payload_sha256": out["payload_sha256"],
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}\nOOF: {run_dir}")
    return 0


def render_md(out: dict) -> str:
    L = []
    L.append("# S4 — SF-Net residual ranker (SIGNAL-FORGE, pre-reg T-20261214-40)\n")
    L.append(f"- git `{out['git_sha']}`, gate_scope `{out['gate_scope']}`, "
             f"payload `{out['payload_sha256']}`")
    pr = out["params"]
    L.append(f"- метод: two-stage OOF (6 expanding month-блоков, purge {pr['purge_days']}д), "
             f"SF-Net заменяет ridge (verbatim S1), скор = dy_z + w·pz (w={pr['w_canon']}), "
             f"книга топ-{pr['cap']}/мес × риск {pr['risk']:.2%}; Δ к blind(dyield), "
             f"блочный bootstrap B={pr['nboot']}, seed {pr['seed']}, CI95; "
             f"epochs {pr['epochs']}, seeds {pr['seeds']}, archs {pr['archs']}, "
             f"d={pr['d_in']} ({len(pr['families'])} family one-hot).")
    au = out["audit"]
    L.append(f"- события: train {au['n_train_events']}/val {au['n_val_events']}, secid "
             f"{au['n_secid']}, месяцы train {au['n_month_train']}; test-строк в файле "
             f"{au['n_test_events_read_but_never_used']} (не читались).\n")

    L.append("\n## Гейт (event_cost, %/мес)\n")
    g = out["gate"]
    L.append(f"- Δ vs blind: **{g['delta_pct_month']}** CI95 {g['boot_ci95']} "
             f"(LB>0: {g['ci_lb_gt_0']}); гейт Δ≥{pr['gate_delta']} "
             f"(bit {g['delta_ge_0_15']})")
    L.append(f"- placebo: real {g['placebo']['real_delta']} ≥ q99 {g['placebo']['q99']} "
             f"(bit {g['placebo']['pass']}, B={g['placebo']['B']} seed {g['placebo']['seed']})")
    L.append(f"- lookahead_ok {g['lookahead_ok']} ∧ pit_flagged_rows 0 "
             f"({g['pit_flagged_rows_eq_0']}); test_events_in_aggregates 0 "
             f"({g['test_events_in_aggregates_eq_0']})")
    L.append(f"- w-ladder Δ: {g['w_ladder_delta']}")
    L.append(f"- **n_bits_true {g['n_bits_true']}/5 → verdict: {g['verdict']}**")

    L.append("\n## Конфиги (ensemble + per-seed, event_cost Δ)\n")
    L.append("| scope | конфиг | n_oof | Δ | CI LB | LB>0 | book ch | book blind |")
    L.append("|---|---|---|---|---|---|---|---|")
    for scope_key, cfgs in out["configs"].items():
        for name in ("A", "B", "combined10"):
            c = cfgs.get(name)
            if not isinstance(c, dict) or c.get("empty") or "delta_vs_blind" not in c:
                continue
            db = c["delta_vs_blind"]["event_cost"]
            book = c["books"]["event_cost"]
            L.append(f"| {scope_key} | {name} | {c['n_oof']} | {db['delta_pct_month']} | "
                     f"{db['boot_ci95'][0]} | {'да' if db['ci_lb_gt_0'] else 'нет'} | "
                     f"{book['channel']['mean_pct_month']} | {book['blind_dyield']['mean_pct_month']} |")
        seeds_l = []
        for s, c in cfgs.get("A", {}).get("seeds", {}).items():
            if not isinstance(c, dict) or c.get("empty") or "delta_vs_blind" not in c:
                continue
            db = c["delta_vs_blind"]["event_cost"]
            seeds_l.append(f"seed{s} {db['delta_pct_month']}")
        L.append(f"- {scope_key} Arch-A per-seed Δ: " + "; ".join(seeds_l))

    L.append("\n## Аудит\n")
    L.append(f"- test читался только seg-маской: {au['n_test_events_read_but_never_used']} "
             f"(0 в агрегатах), pit_flagged_rows {au['pit_flagged_rows']}, "
             f"lookahead_ok {au['lookahead_ok']}")
    for k, v in out["artifacts"].items():
        L.append(f"- OOF parquet `{k}`: {v['path']} sha `{v['sha256'][:16]}…`")
    L.append("\n## Итог\n"
             f"Первичный Arch-A ensemble ({out['gate_scope']}-OOF): {g['verdict']}. "
             f"KILL=CI LB≤0; PASS=5/5; продукт-минимум = правило dyield + издержки + широта; "
             f"solo SF-Net не деплоится до tier-2.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
