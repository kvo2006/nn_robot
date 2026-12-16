"""E0 SF-DS2 (EVENT-FOUNDRY, ADR-0034) — immutable **train-only** event store.

Same 33-column schema as sf_ds1 (S3, `scripts/diag/sf_ds1_20261214.py`), but:

  - M1b dividends re-ingested from **2014** (T-Invest serves dividends since
    2014; store `data/raw/dividends/RUN-20261215-075954-4f86c04/`, 1752 rows)
    so the M1b train history regresses 2016…2023 instead of 2019…2023 — the
    panel-pretrain / M2-weak-supervision store for waves E1–E5.
  - **train-only**: the dividend input is restricted to declarations
    ``declared_date <= TRAIN_END`` (2023-09-12 = last train panel day) so the
    builder **structurally never constructs a val/test M1b event**
    (``n_test_events_read_but_never_used = 0``, ``test_events_in_aggregates
    = 0``, ``val_events_in_aggregates = 0``).  M1a is verbatim E2DS2 **train
    only** (574) — val 210 are excluded, test 0 structural.
  - The split/val/test boundaries are NOT moved (the E-series never consumes
    train rows beyond train_end; frozen read-only, single `test` still E5).

Facts checked (E0): sf_ds1 M1b train 622 / 56 months → sf_ds2 M1b train 950 /
85 months (2016-04-01…2023-09-04); per-month rate; total train events
M1a 574 + M1b 950 = 1524 (vs rough pre-estimate "~1850" — the exact fact wins).

Determinism: no RNG; payload excludes ``generated_utc``; canon == RERUN
byte-identical.  Pre-reg: T-20261215-43.

Output: ``data/processed/sf_ds2/RUN-<id>/sf_ds2.parquet`` (gitignored) +
``reports/sf-ds2-20261215.{json,md}``.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allow `import scripts.diag.sf_ds1...` when run directly
    sys.path.insert(0, str(ROOT))
E2 = ROOT / "data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet"
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
OUT_J = ROOT / "reports" / "sf-ds2-20261215.json"
OUT_MD = ROOT / "reports" / "sf-ds2-20261215.md"
DATA_ROOT = ROOT / "data" / "processed" / "sf_ds2"
S1_J = ROOT / "reports" / "sf-ds1-20261214.json"   # frozen baseline (comparison)

FUT_COST_FRAC = 0.00021   # 2.1 bp round-trip (S2 futures-only, same as sf_ds1)
REQUIRED = 21             # min history before event for feature windows (sf_ds1)
FWD = 5                   # M1b target horizon (strict i+5 < len)
MIN_SERIES = 25           # min series length for M1b
TRAIN_END = pd.Timestamp("2023-09-12")   # last train panel day (frozen, no move)

SCHEMA = [
    "secid", "family", "declared_date", "last_buy_date", "record_date",
    "d_lb", "d_ex", "day", "month", "quarter", "seg",
    "R", "R_d1", "R_d5", "sigma", "sigma_rc",
    "dyield", "dividend_net", "gap", "ret_d",
    "ret_1", "ret_5", "ret_21", "dist_high", "liq_log", "vol_z",
    "age_days", "pv_intra", "pv_range", "value_20",
    "cost_frac", "cost_R", "cost_R_stock",
]


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# Reuse sf_ds1 primitives verbatim (same schema, same PIT semantics).
from scripts.diag import sf_ds1_20261214 as sf1  # noqa: E402


def build_sf_ds2() -> dict:
    e2 = pd.read_parquet(E2)
    for c in ("d_lb", "d_ex", "declared_date", "last_buy_date", "record_date"):
        e2[c] = pd.to_datetime(e2[c])
    div = pd.read_parquet(DIV)
    for c in ("declared_date", "last_buy_date", "record_date"):
        div[c] = pd.to_datetime(div[c], errors="coerce")
    panel = pd.read_parquet(PANEL)
    panel["day"] = pd.to_datetime(panel["day"])
    cal = sf1._per_secid(panel)
    seg_map = sf1._seg_map(panel)

    # --- dividend window: declarations inside the train era only -------------
    div_tr = div[div["declared_date"] <= TRAIN_END].reset_index(drop=True)
    n_div_full = int(len(div))
    n_div_train = int(len(div_tr))

    # --- M1a: verbatim E2DS2, train only (val 210 excluded, test 0) ----------
    m1a_full = sf1.m1a_rows(e2, panel, cal)
    m1a = m1a_full[m1a_full["seg"] == "train"].reset_index(drop=True)

    # --- M1b: 2014 dividends -> train-only by construction --------------------
    m1b, dc = sf1.m1b_rows(div_tr, cal, seg_map)
    n_test_built = int((m1b["seg"] == "test").sum())
    n_val_built = int((m1b["seg"] == "val").sum())
    if n_test_built != 0:
        raise RuntimeError(
            f"sf_ds2 fail-closed: {n_test_built} test M1b rows constructed "
            f"(declared<=train_end must make this structurally impossible)")
    m1b_train = m1b[m1b["seg"] == "train"].reset_index(drop=True)

    full = pd.concat([m1b_train, m1a], ignore_index=True, sort=False)[SCHEMA]
    # canon σ → cost_R (S2 futures-only) for both families (identical to sf_ds1)
    with np.errstate(divide="ignore", invalid="ignore"):
        full["cost_R"] = FUT_COST_FRAC / full["sigma"]
    full["cost_R"] = full["cost_R"].where(
        np.isfinite(full["sigma"]) & (full["sigma"] > 0))

    artefact = full  # train-only by construction
    if artefact["seg"].nunique() != 1 or (artefact["seg"] != "train").any():
        raise RuntimeError("sf_ds2 artefact must be train-only")

    # PIT / lookahead audit (structural, sf_ds1 convention)
    pit_viol = int((m1b["declared_date"] > m1b["day"]).sum())
    lookahead_ok = bool(sf1.FEATURE_MAX_IDX < REQUIRED)

    # --- fact-check vs sf_ds1 (frozen) -----------------------------------------
    s1 = json.loads(S1_J.read_text(encoding="utf-8")) if S1_J.exists() else None
    s1_m1b_tr = (s1 or {}).get("audit", {}).get("seg_counts", {}).get("M1b", {}).get("train")
    s1_m1b_mon = (s1 or {}).get("audit", {}).get("n_months_m1b_trainval")
    n_m1b_tr = int((artefact["family"] == "M1b").sum())
    n_m1b_mon = int(artefact[artefact["family"] == "M1b"]["month"].nunique())
    n_m1a_tr = int((artefact["family"] == "M1a").sum())

    seg_counts = {
        "M1a": {"train": n_m1a_tr, "val": 0, "test": 0},
        "M1b": {"train": n_m1b_tr, "val": 0, "test": 0},
    }

    audit = {
        "n_m1a_events_full": int(len(m1a_full)),     # built then train-filtered
        "n_m1b_built": int(len(m1b)),
        "seg_counts": seg_counts,
        "n_artefact_rows": int(len(artefact)),
        "n_test_events_read_but_never_used": n_test_built,
        "n_val_events_read_but_never_used": n_val_built,
        "test_events_in_aggregates": int((artefact["seg"] == "test").sum()),
        "val_events_in_aggregates": int((artefact["seg"] == "val").sum()),
        "train_only_ok": bool((artefact["seg"] == "train").all()),
        "dividend_window": {
            "n_div_full": n_div_full,
            "n_div_declared_le_train_end": n_div_train,
            "train_end": str(TRAIN_END.date()),
            "filter": "declared_date <= 2023-09-12 (last train panel day)",
        },
        "m1b_fact_check": {
            "n_train_events": n_m1b_tr,
            "n_months": n_m1b_mon,
            "day_range": [str(artefact[artefact["family"] == "M1b"]["day"].min().date()),
                          str(artefact[artefact["family"] == "M1b"]["day"].max().date())],
            "rate_per_month": round(n_m1b_tr / max(n_m1b_mon, 1), 4),
            "sf_ds1_baseline": {"m1b_train_events": s1_m1b_tr,
                                "m1b_trainval_months": s1_m1b_mon},
            "vs_estimate": {
                "estimate_months_78": 78, "fact_months": n_m1b_mon,
                "estimate_events_1850": 1850,
                "fact_total_train": int(len(artefact)),
            },
        },
        "m1b_drops": dc,
        "pit_flagged_rows": int(pit_viol),
        "lookahead_ok": lookahead_ok,
    }

    out = {
        "wave": "E0",
        "pre_reg": "T-20261215-43",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "fut_cost_frac": FUT_COST_FRAC,
            "families": ["M1a", "M1b"],
            "scope": "train-only (immutable panel-pretrain/M2 store)",
            "m1a_source": "E2DS2 verbatim, train only (574)",
            "m1b": {"horizon_days": FWD, "side": "long",
                    "sigma": "readiness raw 19-return ddof=1",
                    "dividend_window": "2014-01-01..2026-12-31, "
                                       "declared<=2023-09-12 (train era)"},
            "schema_ncols": len(SCHEMA),
            "feature_max_idx_before_event": "i-1 (all windows end at day i-1)",
        },
        "audit": audit,
    }
    return out, artefact


def write_artefact(art: pd.DataFrame, rid: str, out: dict) -> Path:
    out_dir = DATA_ROOT / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "sf_ds2.parquet"
    art.to_parquet(p, index=False)
    parquet_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "version": "sf-ds2-1",
        "run_id": rid,
        "git_sha": out["git_sha"],
        "parquet_sha256": parquet_sha,
        "n_rows_train": int(len(art)),
        "seg_counts": out["audit"]["seg_counts"],
        "n_test_events_read_but_never_used":
            out["audit"]["n_test_events_read_but_never_used"],
        "input_sha256": {
            "events_e2": file_sha256(E2),
            "dividends": file_sha256(DIV),
            "xsec_panel": file_sha256(PANEL),
        },
        "payload_sha256": out["payload_sha256"],
        "schema": SCHEMA,
    }
    (out_dir / "run.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return p


def render_md(out: dict) -> str:
    au = out["audit"]
    sc = au["seg_counts"]
    fc = au["m1b_fact_check"]
    L = ["# E0 — SF-DS2: immutable train-only event store (EVENT-FOUNDRY)\n"]
    L.append(f"- pre-reg: **{out['pre_reg']}**, git `{out['git_sha']}`, "
             f"payload `{out['payload_sha256']}`")
    L.append(f"- состав: **M1a** verbatim E2DS2 train ("
             f"{sc['M1a']['train']}) + **M1b** объявление→long-5д, дивиденды с "
             f"2014 (train {sc['M1b']['train']}, val/test 0); строк {au['n_artefact_rows']}")
    L.append(f"- факт-чек ({fc['n_train_events']} соб. / {fc['n_months']} мес, "
             f"{fc['day_range'][0]}…{fc['day_range'][1]}, rate "
             f"{fc['rate_per_month']}/мес): база sf_ds1 M1b train "
             f"{fc['sf_ds1_baseline']['m1b_train_events']} → sf_ds2 "
             f"{fc['n_train_events']}; оценка «~78 мес / ~1850 соб.» → факт "
             f"{fc['n_months']} мес / {fc['vs_estimate']['fact_total_train']} общ. "
             f"(оценка грубая, факт — авторитет)")
    L.append(f"- аудит: только train (bit {au['train_only_ok']}); test прочитан "
             f"{au['n_test_events_read_but_never_used']} (в агрегатах "
             f"{au['test_events_in_aggregates']}), val прочитан "
             f"{au['n_val_events_read_but_never_used']} (в агрегатах "
             f"{au['val_events_in_aggregates']}); PIT-флаги {au['pit_flagged_rows']}; "
             f"lookahead {au['lookahead_ok']}")
    L.append(f"- drops M1b: {au['m1b_drops']}")
    L.append(f"- cost-нога: cost_frac {out['params']['fut_cost_frac']} "
             f"(2.1 бп), cost_R = cost_frac/σ (как sf_ds1)")
    L.append("\n**Статус:** immutable train-only стор для panel-pretrain (E2) / M2; "
             "границы val/test не двигались; `test` не читался/не сжигался; "
             "живая торговля запрещена (G7/G8).")
    return "\n".join(L) + "\n"


def main() -> None:
    out, art = build_sf_ds2()
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    rid = "RUN-" + time.strftime("%Y%m%d-%H%M%S") + "-sfds2"
    parquet_path = write_artefact(art, rid, out)

    OUT_J.write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                default=str), encoding="utf-8")
    OUT_MD.write_text(render_md(out), encoding="utf-8")
    print(json.dumps({"run_id": rid, "parquet": str(parquet_path),
                      "audit": out["audit"],
                      "payload_sha256": out["payload_sha256"]},
                     ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT_J}\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
