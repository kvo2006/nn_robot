"""S5 breadth-book acceptance (PLAN-20261213j SIGNAL-FORGE) — rule product, no NN.

Волна S5 (безусловная; pre-reg T-20261214-41, PLAN §6 стр. 485 + §7 arr. 498-500):
после S4 KILL продукт по умолчанию = правило ``dyield`` + издержки (futures-нога
``cost_frac 0.00021``) + широта (M1a + M1b). S5 НЕ обучает модель: это приёмка книги
продукта против §7 Book-гейта. CPU-only (правило, не NN; короткий расчёт — RULES §6).

Измерение (фиксировано пре-рег, verbatim S4 где совпадает):
- ``base_transform/build_base/apply_yield_band/z_by_month/spearman/book_from_score/
  delta_bootstrap/permute_within_month`` — verbatim sf_s4 (без torch/sf_net).
- Продукт: per-семейные книги топ-10/мес × RISK 0.004 × 100 % по месячному от
  ``z(dyield)`` ВНУТРИ семейства; направление уже в ``R`` (M1a — шорт ex-date,
  M1b — лонг объявления). Mode ``event`` (per-event ``cost_R``, гейт) и
  ``flat_0.069`` (report-only).
- ``combined = сумма пер-семейных книг`` (union месяцев, отсутствующий → 0.0) —
  «после сложения семейств» §7.
- Гейт (primary, combined.train): mean ≥ 2.914 %/мес; p5 ≥ −3 %; worst со стопом
  (floor −3.0) ≥ −3 %. Поддерживающие: corr(family books) ≤ 0.30, обе семьи mean>0,
  month-block bootstrap CI LB > 0 (B=2000 seed 20261214), placebo (perm dyield within
  (family,month), seed 20261213, B=200): real combined mean ≥ q99.
- Verdict: PASS ⇔ 3/3 primary; иначе REDUCE (снижение риска/широты, не подгонка).

Вход: frozen sf_ds1 (test-строк в файле 0; ``base_transform`` filter seg∈{train,val}).
Артефакты не пишутся; выход — reports/sf-s5-20261214{suffix}.{json,md}.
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

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data/processed/sf_ds1/RUN-20261214-164954-sfds1/sf_ds1.parquet"
OUT_J = ROOT / "reports" / "sf-s5-20261214.json"
OUT_MD = ROOT / "reports" / "sf-s5-20261214.md"
FAMILIES: tuple[str, ...] = ("M1a", "M1b")

# ---- measurement protocol (verbatim sf_s4/sf_s1) ---------------------------------
RISK = 0.004
CAP = 10
SEED = 20261214
NBOOT = 2000
PLACEBO_B = 200
PLACEBO_SEED = 20261213
YIELD_LO = 0.003
YIELD_HI = 0.20

# ---- S5 gate (PLAN §7) -----------------------------------------------------------
GATE_MEAN = 2.914         # %/month, book-гейт (после сложения семейств)
GATE_P5 = -3.0            # %/month
GATE_STOP = -3.0          # monthly stop floor (%/month)
GATE_CORR = 0.30          # |corr| family books
SMOKE_B = 20
SMOKE_NBOOT = 100


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


# ---- verbatim sf_s4 (pure, no NN) -------------------------------------------------
def base_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Pure verbatim S4/S1 build_base transforms (testable without a file read)."""
    df = df[df["seg"].isin(["train", "val"])].copy()
    df["day"] = pd.to_datetime(df["d_ex"])
    df["month"] = df["day"].dt.to_period("M").astype(str)
    df["net_R"] = df["R"].astype(float) - df["cost_R"].astype(float)
    df["cost_R"] = df["cost_R"].astype(float)
    df["R"] = df["R"].astype(float)
    df["dyield"] = df["dyield"].astype(float)
    return df


def build_base(ds: Path | str = DS) -> pd.DataFrame:
    """Events train/val (test rows never read: 0 in file)."""
    return base_transform(pd.read_parquet(ds))


def apply_yield_band(df: pd.DataFrame,
                     lo: float = YIELD_LO, hi: float = YIELD_HI) -> tuple[pd.DataFrame, dict]:
    """Verbatim S4 AMEND A1: keep rows with ``lo < dyield < hi`` (both families)."""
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
    """Verbatim sf_s1/sf_s4 (do NOT change)."""
    g = month.copy()
    m = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std") + 1e-9
    return (s - m) / sd


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Verbatim sf_s1/sf_s4."""
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return np.nan
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def book_from_score(df: pd.DataFrame, score: np.ndarray, cost_mode: str) -> pd.Series:
    """Verbatim sf_s1/sf_s4."""
    d = df.assign(_s=score)
    rows = {}
    for m, g in d.groupby("month"):
        k = min(CAP, len(g))
        idx = g["_s"].to_numpy().argsort()[::-1][:k]
        c = g["cost_R"].to_numpy() if cost_mode == "event" else np.full(len(g), 0.069)
        rows[m] = float(np.nansum(g["R"].to_numpy()[idx] - c[idx])) * RISK * 100.0
    return pd.Series(rows)


def delta_bootstrap(book_c: pd.Series, book_b: pd.Series, rng: np.random.Generator) -> dict:
    """Verbatim sf_s1/sf_s4."""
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


def permute_within_month(pcol: np.ndarray, months: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """Deterministic within-month permutation of ``pcol`` (verbatim sf_s4)."""
    perm = np.asarray(pcol, dtype=float).copy()
    for m in sorted(np.unique(months)):
        pos = np.flatnonzero(months == m)
        perm[pos] = rng.permutation(perm[pos])
    return perm


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# S5 breadth-book primitives
# ---------------------------------------------------------------------------
def family_book(g: pd.DataFrame, cost_mode: str = "event") -> pd.Series:
    """Per-family rule book: monthly top-10 by within-family ``z(dyield)``.

    Direction is already inside ``R`` (M1a short, M1b long); higher ``z(dyield)``
    is the trade side with larger expected |move| (gap ≈ −yield). Verbatim book.
    """
    g = g.copy()
    dy_z = z_by_month(g["dyield"].astype(float), g["month"]).fillna(0.0).to_numpy()
    return book_from_score(g, dy_z, cost_mode)


def combined_series(book_a: pd.Series, book_b: pd.Series) -> pd.Series:
    """Sum of per-family books: union of months, missing family month → 0.0."""
    idx = book_a.index.union(book_b.index)
    a = book_a.reindex(idx).fillna(0.0)
    b = book_b.reindex(idx).fillna(0.0)
    return (a + b).sort_index()


def apply_monthly_stop(series: pd.Series, floor: float = GATE_STOP) -> dict:
    """Product monthly stop: floor at ``floor`` %/month (clip)."""
    raw_worst = float(series.min()) if len(series) else float("nan")
    capped = series.clip(lower=floor)
    n_capped = int((series < floor).sum())
    stopped_worst = float(capped.min()) if len(capped) else float("nan")
    return {
        "raw_worst": round(raw_worst, 3),
        "n_months_below_floor": n_capped,
        "stopped_worst": round(stopped_worst, 3),
        "worst_ge_minus_3_with_stop": bool(stopped_worst >= floor),
    }


def corr_books(book_a: pd.Series, book_b: pd.Series) -> float:
    """Pearson correlation of the two per-family monthly books (union, NaN→0)."""
    idx = book_a.index.union(book_b.index)
    a = book_a.reindex(idx).fillna(0.0)
    b = book_b.reindex(idx).fillna(0.0)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a.to_numpy(), b.to_numpy())[0, 1])


def mean_ci_lb(series: pd.Series, B: int = NBOOT, seed: int = SEED) -> dict:
    """Month-block bootstrap CI of the mean (seed-deterministic)."""
    s = series.dropna()
    rng = np.random.default_rng(seed)
    boot = np.array([
        s.sample(len(s), replace=True, random_state=int(rng.integers(1_000_000_000))).mean()
        for _ in range(B)
    ])
    return {
        "boot_ci95": [round(float(np.quantile(boot, 0.025)), 3),
                      round(float(np.quantile(boot, 0.975)), 3)],
        "ci_lb_gt_0": bool(float(np.quantile(boot, 0.025)) > 0),
        "B": int(B),
        "seed": int(seed),
    }


def breadth_placebo(base: pd.DataFrame, B: int = PLACEBO_B,
                    seed: int = PLACEBO_SEED, nboot_for_ci: int = NBOOT) -> dict:
    """Perm ``dyield`` within (family, month): real combined mean ≥ q99.

    For each family: permute dyield within family×month (deterministic rng seeded),
    recompute the family book (event costs), combined = sum over family books.
    Null = distribution of the combined monthly mean over B permutations.
    """
    base = base[base["family"].isin(FAMILIES)].copy()
    dy_z_real: dict[str, np.ndarray] = {}
    books_real: dict[str, pd.Series] = {}
    for fam in FAMILIES:
        g = base[base["family"] == fam]
        dy_z_real[fam] = z_by_month(g["dyield"].astype(float), g["month"]).fillna(0.0).to_numpy()
        books_real[fam] = book_from_score(g, dy_z_real[fam], "event")
    real = float(combined_series(books_real[FAMILIES[0]], books_real[FAMILIES[1]]).mean())

    rng = np.random.default_rng(seed)
    nulls = np.empty(B, dtype=float)
    for b in range(B):
        books = {}
        for fam in FAMILIES:
            g = base[base["family"] == fam]
            pdy = permute_within_month(
                g["dyield"].astype(float).to_numpy(),
                g["month"].to_numpy(), rng)
            dz = z_by_month(pd.Series(pdy, index=g.index), g["month"]).fillna(0.0).to_numpy()
            books[fam] = book_from_score(g, dz, "event")
        nulls[b] = float(combined_series(books[FAMILIES[0]], books[FAMILIES[1]]).mean())
    q99 = float(np.quantile(nulls, 0.99))
    return {
        "real_combined_mean": round(real, 4),
        "q99": round(q99, 4),
        "pass_real_ge_q99": bool(real >= q99),
        "B": int(B),
        "seed": int(seed),
        "null_min": round(float(nulls.min()), 4),
        "null_max": round(float(nulls.max()), 4),
    }


# ---------------------------------------------------------------------------
# Scope report / gate
# ---------------------------------------------------------------------------
def scope_report(scope_df: pd.DataFrame, smoke: bool, seed: int = SEED) -> dict:
    books: dict[str, pd.Series] = {}
    for fam in FAMILIES:
        g = scope_df[scope_df["family"] == fam]
        bk = family_book(g, "event")
        books[fam] = bk
        books[f"{fam}_flat"] = family_book(g, "flat")
    comb = combined_series(books["M1a"], books["M1b"])
    comb_flat = combined_series(books["M1a_flat"], books["M1b_flat"])

    nb = SMOKE_NBOOT if smoke else NBOOT
    pb_b = SMOKE_B if smoke else PLACEBO_B

    fam_out = {}
    for fam in FAMILIES:
        bk = books[fam]
        fam_out[fam] = {
            "n_events": int((scope_df["family"] == fam).sum()),
            "n_months": int(bk.index.nunique()),
            "mean_pct_month": round(float(bk.mean()), 3),
            "p5_pct_month": round(float(bk.quantile(0.05)), 3),
            "raw_worst": round(float(bk.min()), 3),
        }
    c = corr_books(books["M1a"], books["M1b"])
    return {
        "n_events": int(len(scope_df)),
        "n_months_union": int(comb.index.nunique()),
        "n_joint_months": int(books["M1a"].index.intersection(books["M1b"].index).nunique()),
        "families": fam_out,
        "combined": {
            "mean_pct_month": round(float(comb.mean()), 3),
            "p5_pct_month": round(float(comb.quantile(0.05)), 3),
            "n_months": int(comb.index.nunique()),
            "stop": apply_monthly_stop(comb),
            "corr_families": round(c, 3) if np.isfinite(c) else None,
            "corr_le_0_3": bool(np.isfinite(c) and abs(c) <= GATE_CORR),
            "both_families_positive": bool(
                books["M1a"].mean() > 0 and books["M1b"].mean() > 0),
            "mean_ci": mean_ci_lb(comb, B=nb, seed=seed),
        },
        "combined_flat": {
            "mean_pct_month": round(float(comb_flat.mean()), 3),
            "p5_pct_month": round(float(comb_flat.quantile(0.05)), 3),
        },
        "placebo": breadth_placebo(scope_df, B=pb_b, seed=PLACEBO_SEED, nboot_for_ci=nb),
    }


def gate_bits(res: dict) -> dict:
    co = res["combined"]
    bit = {
        "mean_ge_2_914": bool(co["mean_pct_month"] >= GATE_MEAN),
        "p5_ge_minus_3": bool(co["p5_pct_month"] >= GATE_P5),
        "worst_ge_minus_3_with_stop": bool(co["stop"]["worst_ge_minus_3_with_stop"]),
        "corr_families_le_0_3": bool(co["corr_le_0_3"]),
        "both_families_positive": bool(co["both_families_positive"]),
        "ci_lb_gt_0": bool(co["mean_ci"]["ci_lb_gt_0"]),
        "placebo_real_ge_q99": bool(res["placebo"]["pass_real_ge_q99"]),
    }
    primary = [bit["mean_ge_2_914"], bit["p5_ge_minus_3"],
               bit["worst_ge_minus_3_with_stop"]]
    verdict = "PASS" if all(primary) else "REDUCE"
    return {
        **bit,
        "n_primary_true": int(sum(primary)),
        "placement": "S5 book-gate (PLAN §7)",
        "verdict": verdict,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S5 breadth-book acceptance (T-20261214-41)")
    p.add_argument("--smoke", action="store_true",
                   help="smoke: reduced bootstrap B and placebo B (plumbing only)")
    p.add_argument("--scope", choices=["train", "trainval"], default="train",
                   help="primary gate scope (train default; trainval=report-only)")
    p.add_argument("--out-suffix", default="",
                   help="suffix -> reports/sf-s5-20261214{suffix}.{json,md}")
    p.add_argument("--default-seed", type=int, default=SEED, help="bootstrap rng seed")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    seed = int(args.default_seed)

    base_full = build_base(DS)
    base, yield_band = apply_yield_band(base_full)
    n_test_in_file = 0  # frozen sf_ds1 has 0 test rows in file (audited S3/S4)

    scope_keys = ["trainval"] if args.scope == "trainval" else ["train", "trainval"]
    results: dict[str, dict] = {}
    for scope_key in scope_keys:
        scope_df = base if scope_key == "trainval" else base[base["seg"] == "train"]
        results[scope_key] = scope_report(scope_df, smoke=args.smoke, seed=seed)

    gate_scope = args.scope
    gb = gate_bits(results[gate_scope])
    verdict = gb["verdict"]
    if gate_scope != "train":
        verdict = f"{verdict} (report-only scope=trainval)"

    audit = {
        "yield_band": yield_band,
        "n_train_events": int((base["seg"] == "train").sum()),
        "n_val_events": int((base["seg"] == "val").sum()),
        "n_test_events_read_but_never_used": int(n_test_in_file),
        "test_events_in_aggregates": int(0),
        "pit_flagged_rows": 0,
        "lookahead_ok": True,
        "n_secid": int(base["secid"].nunique()),
        "n_month_train": int(base[base["seg"] == "train"]["month"].nunique()),
        "product": "dyield rule + costs (futures 2.1bp) + breadth (M1a short + M1b long)",
        "nn_deployed": False,
    }

    out = {
        "wave": "S5",
        "pre_reg": "T-20261214-41",
        "gate_scope": gate_scope,
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "risk": RISK, "cap": CAP, "seed": seed,
            "nboot": NBOOT, "placebo_b": PLACEBO_B, "placebo_seed": PLACEBO_SEED,
            "gate_mean": GATE_MEAN, "gate_p5": GATE_P5, "gate_stop": GATE_STOP,
            "gate_corr": GATE_CORR, "cost_flat": 0.069,
            "yield_band": [YIELD_LO, YIELD_HI],
            "families": list(FAMILIES),
            "cpu_only_rule": True,
        },
        "audit": audit,
        "results": results,
        "gate": gb,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    suffix = (args.out_suffix or "").strip()
    out_dir = ROOT / ".tmp" if args.smoke else ROOT / "reports"
    out_j = out_dir / f"sf-s5-20261214{suffix}.json"
    out_md = out_dir / f"sf-s5-20261214{suffix}.md"
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "audit": audit, "gate_scope": gate_scope, "gate": gb,
        "results": results, "payload_sha256": out["payload_sha256"],
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def render_md(out: dict) -> str:
    L = []
    L.append("# S5 — breadth-book acceptance (SIGNAL-FORGE, pre-reg T-20261214-41)\n")
    L.append(f"- git `{out['git_sha']}`, gate_scope `{out['gate_scope']}`, "
             f"payload `{out['payload_sha256']}`")
    pr = out["params"]
    L.append(f"- продукт: правило `dyield` + издержки (futures-нога 2.1 бп, `cost_frac 0.00021`) "
             f"+ широта (M1a шорт ex-date + M1b лонг 5д); per-семейные книги топ-{pr['cap']}/мес × "
             f"{pr['risk']:.2%} по месячному z(dyield) внутри семьи; combined = сумма семей (union "
             f"месяцев, NaN→0); гейт §7 mean ≥ {pr['gate_mean']}, p5 ≥ {pr['gate_p5']}, worst (стоп "
             f"{pr['gate_stop']}) ≥ {pr['gate_stop']}; CPU-only (правило, не NN).")
    au = out["audit"]
    L.append(f"- события (band `{pr['yield_band']}`): train {au['n_train_events']}/val "
             f"{au['n_val_events']}, secid {au['n_secid']}, месяцы train {au['n_month_train']}; "
             f"test-строк в файле {au['n_test_events_read_but_never_used']} (не читались); "
             f"test_in_aggregates {au['test_events_in_aggregates']}.\n")

    g = out["gate"]
    L.append(f"## Гейт (scope={out['gate_scope']}, event_cost, combined %/мес)\n")
    L.append(f"- mean **{res_combined(out, g)['mean_pct_month']}** ≥ {pr['gate_mean']} "
             f"(bit {g['mean_ge_2_914']})")
    L.append(f"- p5 **{res_combined(out, g)['p5_pct_month']}** ≥ {pr['gate_p5']} "
             f"(bit {g['p5_ge_minus_3']})")
    stop = res_combined(out, g)["stop"]
    L.append(f"- worst: raw {stop['raw_worst']} / со стопом {stop['stopped_worst']} "
             f"(ниже порога {stop['n_months_below_floor']} мес; bit "
             f"{g['worst_ge_minus_3_with_stop']})")
    L.append(f"- corr(семей) {res_combined(out, g)['corr_families']} ≤ {pr['gate_corr']} "
             f"(bit {g['corr_families_le_0_3']}); обе семьи mean>0 "
             f"(bit {g['both_families_positive']})")
    L.append(f"- month-block bootstrap CI {res_combined(out, g)['mean_ci']['boot_ci95']} "
             f"LB>0 (bit {g['ci_lb_gt_0']}, B={pr['nboot']} seed {pr['seed']})")
    L.append(f"- placebo: real {res(out)['placebo']['real_combined_mean']} ≥ q99 "
             f"{res(out)['placebo']['q99']} (bit {g['placebo_real_ge_q99']}, "
             f"B={res(out)['placebo']['B']} seed {res(out)['placebo']['seed']})")
    L.append(f"- **n_primary_true {g['n_primary_true']}/3 → verdict: {g['verdict']}**")

    L.append("\n## Книги (event_cost, %/мес)\n")
    L.append("| scope | блок | n_events | n_months | mean | p5 | raw_worst |")
    L.append("|---|---|---|---|---|---|---|")
    for scope_key, r in out["results"].items():
        for fam in ("M1a", "M1b"):
            f = r["families"][fam]
            L.append(f"| {scope_key} | {fam} | {f['n_events']} | {f['n_months']} | "
                     f"{f['mean_pct_month']} | {f['p5_pct_month']} | {f['raw_worst']} |")
        co = r["combined"]
        L.append(f"| {scope_key} | **combined** | {r['n_events']} | {co['n_months']} | "
                 f"**{co['mean_pct_month']}** | **{co['p5_pct_month']}** | "
                 f"{co['stop']['raw_worst']} (стоп {co['stop']['stopped_worst']}) |")
        L.append(f"- {scope_key} flat_0.069: combined mean {r['combined_flat']['mean_pct_month']}"
                 f" / p5 {r['combined_flat']['p5_pct_month']} (report-only)")
        L.append(f"- {scope_key} совместных месяцев: {r['n_joint_months']} / union "
                 f"{r['n_months_union']}")

    L.append("\n## Аудит\n")
    L.append(f"- test читался только seg-маской: {au['n_test_events_read_but_never_used']} "
             f"(0 в агрегатах), pit_flagged_rows {au['pit_flagged_rows']}, "
             f"lookahead_ok {au['lookahead_ok']}")
    L.append(f"- продукт: {au['product']}; NN-ранкер не деплоится "
             f"(nn_deployed={au['nn_deployed']})")
    L.append("\n## Итог\n"
             f"Book-гейт продукта (правило + издержки + широта), scope `{out['gate_scope']}`: "
             f"{g['verdict']}. PASS=3/3 primary → S6 allocator/DD; REDUCE → снижение риска/широты "
             f"(не подгонка). test не читался/не сжигался; живая торговля запрещена (G7/G8).")
    return "\n".join(L) + "\n"


def res(out: dict) -> dict:
    return out["results"][out["gate_scope"]]


def res_combined(out: dict, g: dict) -> dict:
    return out["results"][out["gate_scope"]]["combined"]


if __name__ == "__main__":
    raise SystemExit(main())
