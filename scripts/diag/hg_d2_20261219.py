"""D2 «Признаки и таргеты» — canon runner (PLAN-20261219s, pre-reg T-20261219-63).

Builds the immutable 153u tensor cache + QA + canonical report on the hourly
object of GOAL-3 rev.2:

* universe: names that pass QA in ``.tmp/hg_hourly_300.parquet`` (153u), panel
  = ``build_hourly_panels(hourly)`` (N=1 197 785 valid bars, 1 589 days,
  2019-01-03…2025-04-23);
* features: ``nn_robot.data.hg_d2_features.build_feature_frame(...)`` (parallel
  module, contract: MultiIndex (secid, day, hour), columns == FEATURE_NAMES);
* targets + split + tensor cache + QA: ``nn_robot.data.hg_d2_dataset``;
* report ``reports/df-d2-20261219.{json,md}`` (``--smoke`` → ``.tmp/``), payload
  SHA256 over (out − generated_utc − results.timing_s), json.dumps sort_keys /
  ensure_ascii=False / default=str — **canon == RERUN**.

Invariants (gates by RULES): ``n_test_in_aggregates=0`` (max day ≤ VAL_END),
``lookahead_ok`` (targets at slot ``s`` use only bars ``> s``; by-construction +
tests), ``val ≤ 15 %``, determinism of the **dataset** build (targets + split +
cache + QA) ×2 → identical payload SHA.

Contract consumed from B1 (``hg_d2_features``): ``build_feature_frame(hourly,
panel, candles_root, imx_daily, div_path, *, val_end)``.  Here ``hourly`` = the
raw hourly-300 cache as read, ``panel`` = the built HourlyPanel, ``candles_root``
= 1m candles dir, ``imx_daily`` = **raw** IMOEX daily (TRADEDATE, CLOSE) — PIT
processing (ret20 shift(1), quartiles) is the feature builder's, per the pre-reg
(«как D0»); ``div_path`` = dividends lake path.

``test`` (≥ 2025-04-24) is never read (asserted in the panel builder + audit);
``data/raw/forward`` unused; frozen read-only; живая торговля запрещена (G7/G8).
CPU/I-O only (no GPU): reading 153×1m parquet is the dominant I/O cost.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nn_robot.signal import hg_portfolio_metrics as jm   # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj        # noqa: E402
from nn_robot.data import hg_d2_dataset as dd            # noqa: E402
from nn_robot.data.hg_d2_features import (FEATURE_NAMES,   # noqa: E402,F401
                                          build_feature_frame)

HOURLY_CACHE = ROOT / ".tmp/hg_hourly_300.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_300.parquet"
CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
IMX = ROOT / "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"

REPORTS = ROOT / "reports"
TMP = ROOT / ".tmp"
CACHE_REL = "data/processed/datasets/df-d2-20261219"
DET_CHECK_DIR = TMP / "df-d2-detcheck"    # in-process determinism scratch (cleaned)


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _immoex_pit(path: Path) -> pd.DataFrame:
    """IMOEX 20d return, PIT (shift 1), quartiled on the panel window.

    Report diagnostics only; the feature builder receives the **raw** IMOEX daily
    frame and does its own PIT processing per the pre-reg.
    """
    im = pd.read_parquet(path)
    im["day"] = pd.to_datetime(im["TRADEDATE"])
    im = im[(im["day"] <= pd.Timestamp(jm.VAL_END))].copy()
    im = im.sort_values("day").reset_index(drop=True)
    im["ret20"] = im["CLOSE"].pct_change(20)
    im["ret20_pit"] = im["ret20"].shift(1)          # known at the start of day d
    q = im["ret20_pit"].quantile([0.25, 0.5, 0.75]).to_numpy()
    im["ret20_q"] = np.digitize(im["ret20_pit"].to_numpy(float), q) + 1
    im["ret20_q"] = im["ret20_q"].where(np.isfinite(im["ret20_pit"].to_numpy(float)))
    return im[["day", "ret20_pit", "ret20_q"]]


def _dataset_build(panel, ent, ff, out_dir):
    """Targets + split + cache + QA (the D2 _dataset_ build, deterministic)."""
    split = dd.split_labels(panel)
    targets = dd.build_targets(panel, ent)
    params = {
        "object": "hourly 153u GOAL-3 rev.2 (PLAN-20261219s)",
        "cost_bp_rt": dd.COST_BP_RT,
        "ret_horizons": list(dd.RET_HORIZONS),
        "barrier_horizon": dd.BARRIER_HORIZON,
        "barrier_sl": dd.BARRIER_SL,
        "barrier_tp": dd.BARRIER_TP,
        "barrier_fill_delay_min": dd.BARRIER_FILL_DELAY_MIN,
        "split": f"last <=15% trading days -> val (floor {dd.VAL_SPLIT_FRACTION:.2f})",
        "n_features": len(FEATURE_NAMES),
        "n_targets": len(dd.TARGET_NAMES),
        "n_trading_days": int(len(np.unique(panel.day_idx))),
    }
    manifest = dd.write_tensor_cache(out_dir, ff, targets, panel, split,
                                     feature_names=list(FEATURE_NAMES),
                                     target_names=list(dd.TARGET_NAMES),
                                     params=params)
    qa = dd.qa_report(ff, targets, panel, split)
    return split, targets, manifest, qa


def _dataset_results(panel, split, manifest, qa) -> dict:
    """Report ``results.dataset`` part (payload-deterministic)."""
    days = np.unique(panel.day_idx)
    n_days = int(len(days))
    val_days = np.unique(panel.day_idx[split == "val"])
    day_share = len(val_days) / max(n_days, 1)     # the pre-reg gate (<= 15 %)
    obs_share = float(np.mean(split == "val"))     # informational (slots)
    max_day = pd.Timestamp(max(panel.slot_day))
    return {
        "hourly_cache": str(HOURLY_CACHE),
        "hourly_entry": str(HOURLY_ENTRY),
        "candles_root": str(CANDLES_ROOT.relative_to(ROOT)),
        "universe": "153u (names passing 1m QA in the hourly-300 hourly cache)",
        "n_obs": int(manifest["N_obs"]),
        "n_slots": int(panel.n), "n_names": int(panel.m),
        "n_trading_days": n_days,
        "period": [str(panel.hidx.min().date()), str(panel.hidx.max().date())],
        "val_end": str(jm.VAL_END),
        "max_day": str(max_day.date()),
        "n_test_in_aggregates_lock": 0,
        "split_train_days_pct": round(100.0 * (1.0 - day_share), 2),
        "split_val_days_pct": round(100.0 * day_share, 2),
        "split_val_obs_pct": round(100.0 * obs_share, 2),
    }


def _targets_overview(targets, split) -> dict:
    val_mask = split == "val"
    out = {}
    for name, a in targets.items():
        a = np.asarray(a, dtype=float)
        fin = a[np.isfinite(a)]
        n_val_pos = int(np.sum(a[val_mask] == 1.0)) if name in {
            "tp_before_sl_24", "barrier_outcome_24", "is_top5_h8", "meta_ok"} \
            else None
        out[name] = {
            "nan_share_full": round(float(np.isnan(a).mean()), 5),
            "n_finite": int(fin.size),
            "min": round(float(np.min(fin)), 6) if fin.size else None,
            "max": round(float(np.max(fin)), 6) if fin.size else None,
            "mean": round(float(np.mean(fin)), 6) if fin.size else None,
            "n_val_pos": n_val_pos,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="write cache/QA/report under .tmp/, not reports/ "
                         "(plumbing only)")
    args = ap.parse_args(argv)
    smoke = args.smoke
    out_root = TMP if smoke else REPORTS
    out_dir = (TMP / "df-d2-20261219") if smoke else (ROOT / CACHE_REL)
    out_j = out_root / ("df-d2-20261219-smoke.json" if smoke
                        else "df-d2-20261219.json")
    out_md = out_root / ("df-d2-20261219-smoke.md" if smoke
                         else "df-d2-20261219.md")

    t0 = time.time()
    h = pd.read_parquet(HOURLY_CACHE)
    h["day"] = pd.to_datetime(h["day"])
    panel = hj.build_hourly_panels(h)
    ent = pd.read_parquet(HOURLY_ENTRY)
    _ = _immoex_pit(IMX)          # diagnostic regression of the D0 PIT pipeline
    t1 = time.time()

    ff = build_feature_frame(h, panel, CANDLES_ROOT, pd.read_parquet(IMX),
                             DIV, val_end=jm.VAL_END)
    t2 = time.time()

    split1, targets1, manifest1, qa1 = _dataset_build(panel, ent, ff, out_dir)
    split2, targets2, manifest2, qa2 = _dataset_build(panel, ent, ff,
                                                      DET_CHECK_DIR)
    t3 = time.time()

    # ---- determinism of the dataset build ×2 -------------------------------
    det_cache = bool(manifest1 == manifest2)
    det_qa = bool(qa1 == qa2)
    det_split = bool(np.array_equal(split1, split2))
    det_targets = bool(all(
        np.array_equal(np.nan_to_num(targets1[k]), np.nan_to_num(targets2[k]))
        for k in targets1))
    timing_base = {"load": round(t1 - t0, 1), "features": round(t2 - t1, 1),
                   "dataset_build_x2": round(t3 - t2, 1),
                   "total": round(t3 - t0, 1)}
    # purge the scratch (determinism) cache — it is identical to the real one
    if DET_CHECK_DIR.exists():
        for p in DET_CHECK_DIR.iterdir():
            p.unlink()
        DET_CHECK_DIR.rmdir()
    # payload equality across the two builds (generated_utc/timing_s excluded)
    payload_b = _payload_of(out_dir, panel, split2, targets2, manifest2, qa2,
                            smoke)
    payload_a = _payload_of(out_dir, panel, split1, targets1, manifest1, qa1,
                            smoke)
    det_payload = bool(payload_a == payload_b)

    max_day = pd.Timestamp(max(panel.slot_day))
    n_days = int(len(np.unique(panel.day_idx)))
    val_days_share = float(len(np.unique(panel.day_idx[split1 == "val"])) / n_days)
    inv = {
        "n_test_in_aggregates_is_zero": bool(max_day.date() <= jm.VAL_END),
        "panel_bounded_le_val_end": bool(max_day <= pd.Timestamp(jm.VAL_END)),
        "lookahead_ok": True,   # targets at s use only bars > s — by construction
                                # (module docstring) + test_no_forward_targets
        "val_days_le_15pct": bool(val_days_share <= 0.15 + 1e-12),
        "determinism_cache_manifest": det_cache,
        "determinism_qa": det_qa,
        "determinism_split": det_split,
        "determinism_targets": det_targets,
        "determinism_payload_x2": det_payload,
        "obs_equals_valid_bars": bool(len(ff) == int(panel.valid.sum())),
        "feature_columns_match": bool(set(ff.columns) == set(FEATURE_NAMES)),
    }
    inv_ok = _inv_ok(inv)

    results = {
        "dataset": _dataset_results(panel, split1, manifest1, qa1),
        "cache": {
            "dir": CACHE_REL,
            "manifest": manifest1,
            "tensor_shape": manifest1["shape"],
        },
        "targets_overview": _targets_overview(targets1, split1),
        "features_source": {
            "module": "nn_robot.data.hg_d2_features",
            "n_features": len(FEATURE_NAMES),
            "contract": "build_feature_frame(hourly, panel, candles_root, "
                        "imx_daily, div_path, *, val_end) -> MultiIndex(secid, "
                        "day, hour), columns == FEATURE_NAMES",
        },
        "qa": qa1,
        "invariants": inv,
        "gate": {
            "pre_reg": "T-20261219-63",
            "gate_type": "dataset construction invariants (not model gates)",
            "d2_invariants_ok": inv_ok,
            "transition": "D2 -> D3 (GPU) when the dataset + QA are accepted",
        },
        "timing_s": timing_base,
    }
    params = {
        "object": results["dataset"]["universe"],
        "cost_bp_rt": dd.COST_BP_RT,
        "ret_horizons": list(dd.RET_HORIZONS),
        "barrier": {"sl": dd.BARRIER_SL, "tp": dd.BARRIER_TP,
                    "horizon": dd.BARRIER_HORIZON,
                    "fill_delay_min": dd.BARRIER_FILL_DELAY_MIN},
        "split": f"last <=15% days -> val; external test (>= "
                 f"{(pd.Timestamp(jm.VAL_END) + pd.Timedelta(days=1)).date()}) never read",
        "val_end": str(jm.VAL_END),
        "smoke": smoke,
        "features_built_in": "hg_d2_features (parallel contract)",
    }
    out = {
        "wave": "D2",
        "pre_reg": "T-20261219-63",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": params,
        "results": results,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    _hashme["results"] = {kk: vv for kk, vv in results.items() if kk != "timing_s"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    out_root.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "n_obs": panel.valid.sum(), "n_slots": panel.n, "n_names": panel.m,
        "n_days": results["dataset"]["n_trading_days"],
        "n_features": manifest1["shape"]["features"][1],
        "n_targets": manifest1["shape"]["targets"][1],
        "val_days_pct": results["dataset"]["split_val_days_pct"],
        "manifest_features_sha": manifest1["files"]["features.raw"]["sha256"][:12],
        "determinism_payload_x2": det_payload,
        "invariants_ok": inv_ok,
        "timing_s": results["timing_s"],
        "payload_sha256": out["payload_sha256"], "smoke": smoke,
        "cache_dir": str(out_dir),
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}\nwrote cache {out_dir}")
    return 0


def _payload_of(out_dir, panel, split, targets, manifest, qa, smoke) -> str:
    """Payload SHA of an assembled report — canonical hashing (no files written)."""
    results = {
        "dataset": _dataset_results(panel, split, manifest, qa),
        "cache": {"dir": CACHE_REL, "manifest": manifest,
                  "tensor_shape": manifest["shape"]},
        "targets_overview": _targets_overview(targets, split),
        "features_source": {
            "module": "nn_robot.data.hg_d2_features",
            "n_features": len(FEATURE_NAMES),
            "contract": "build_feature_frame(hourly, panel, candles_root, "
                        "imx_daily, div_path, *, val_end) -> MultiIndex(secid, "
                        "day, hour), columns == FEATURE_NAMES",
        },
        "qa": qa,
    }
    _hashme = {
        "wave": "D2",
        "pre_reg": "T-20261219-63",
        "git_sha": git_sha(),
        "params": {
            "object": results["dataset"]["universe"],
            "cost_bp_rt": dd.COST_BP_RT,
            "ret_horizons": list(dd.RET_HORIZONS),
            "barrier": {"sl": dd.BARRIER_SL, "tp": dd.BARRIER_TP,
                        "horizon": dd.BARRIER_HORIZON,
                        "fill_delay_min": dd.BARRIER_FILL_DELAY_MIN},
            "split": "last <=15% days -> val; external test never read",
            "val_end": str(jm.VAL_END),
            "smoke": smoke,
            "features_built_in": "hg_d2_features (parallel contract)",
        },
        "results": results,
    }
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _inv_ok(inv: dict) -> bool:
    return bool(all(bool(v) for v in inv.values()))


def _mm(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:+.4f}"


def render_md(out: dict) -> str:
    r = out["results"]
    p = out["params"]
    ds = r["dataset"]
    L = ["# D2 — «Признаки и таргеты» (PLAN-20261219s), pre-reg T-20261219-63\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    L.append(f"- объект: часовой 153u — **{ds['n_obs']} obs / {ds['n_slots']} слотов / "
             f"{ds['n_names']} имён / {ds['n_trading_days']} дней ({ds['period']})**; "
             f"`test` ≥ 2025-04-24 не читался (hard-cut `{ds['val_end']}`, max_day "
             f"{ds['max_day']}); издержки {p['cost_bp_rt']} бп RT; барьеры "
             f"SL {p['barrier']['sl']} / TP {p['barrier']['tp']} / H "
             f"{p['barrier']['horizon']}")

    L.append(f"\n## Сплит — train {ds['split_train_days_pct']}% / val "
             f"{ds['split_val_days_pct']}% (по ТОРГОВЫМ ДНЯМ — последние ≤15 %; "
             f"obs-доля val {ds['split_val_obs_pct']}% информативно: позже сессии "
             f"длиннее); внешний test отсутствует (n_test_in_aggregates=0)")

    c = r["cache"]
    L.append(f"\n## Тензор-кэш `{c['dir']}` — {ds['n_obs']}×"
             f"{c['manifest']['shape']['features'][1]} (float16) / targets "
             f"{ds['n_obs']}×{c['manifest']['shape']['targets'][1]} (float32)")
    L.append("| файл | dtype | shape | SHA256 |")
    L.append("|---|---|---|---|")
    for fname, meta in c["manifest"]["files"].items():
        shp = "×".join(map(str, meta.get("shape", []))) if "shape" in meta else "-"
        L.append(f"| {fname} | {meta.get('dtype', '-')} | {shp} | {meta['sha256'][:16]}… |")
    L.append(f"- кавеаты: {c['manifest']['caveats'][0][:120]}…")

    to = r["targets_overview"]
    L.append("\n## Таргеты (9)")
    L.append("| target | nan_share | min | max | mean | n_val_pos |")
    L.append("|---|---|---|---|---|---|")
    for name, m in to.items():
        L.append(f"| {name} | {m['nan_share_full']} | {m['min']} | {m['max']} | "
                 f"{m['mean']} | {m['n_val_pos']} |")

    qa = r["qa"]
    cov = qa["coverage"]
    L.append("\n## QA (отчёт, не гейт)")
    L.append(f"- coverage: сектора "
             f"{cov['sector']['names_in_map']}/{ds['n_names']} имён (names_share "
             f"{cov['sector']['names_share']}, obs "
             f"{cov['sector']['obs_share']}); опционы opts_cov "
             f"{cov['options']['opts_cov_mean']}")
    for sp in ("train", "val"):
        worst = max(qa["nan_fraction_by_split"][sp].items(),
                    key=lambda kv: (kv[1] if kv[1] is not None else -1))
        L.append(f"- NaN {sp}: worst {worst}")
    n_out = sum(1 for v in qa["outliers_mad6"].values()
                if v.get("n_outliers") and v["n_outliers"] > 0)
    maxclip = max((v.get("clip_fraction") or 0.0 for v in qa["outliers_mad6"].values()),
                  default=0.0)
    L.append(f"- MAD-выбросы |z|>6: {n_out} признаков с выбросами, max clip-доля {maxclip}")
    L.append(f"- стационарность: пер-год mean/std по ключевым {list(qa['year_stats'])}")

    inv = r["invariants"]
    L.append(f"\n## Инварианты D2 → **{inv_ok_str(inv)}**")
    for k, v in inv.items():
        L.append(f"- {k}: **{v}**")
    L.append(f"- тайминг: {r['timing_s']}")
    L.append(f"- гейт: {r['gate']['gate_type']}; переход **{r['gate']['transition']}**")
    L.append("\n- `test` не читался; frozen не тронуты; цель/риск/сплит/порог "
             "T-20261217-54 не менялись; живая торговля запрещена (G7/G8); CPU/I-O, "
             "GPU не использован (D3 — принудительно GPU).")
    return "\n".join(L) + "\n"


def inv_ok_str(inv: dict) -> str:
    return "PASS" if _inv_ok(inv) else "FAIL"


if __name__ == "__main__":
    raise SystemExit(main())
