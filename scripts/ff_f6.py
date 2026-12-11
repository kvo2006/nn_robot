"""F6 forced-flow mechanism passports CLI: M2 (closing auction) / M3 (expiry).

Runs both mechanism passports (CPU-only, numpy/pandas) per PLAN-20261211i
"6-F6" protocol (passport -> baseline -> model -> gate):

    M2  closing-auction imbalance (18:45 MSK): tick-rule-signed volume over
        minutes 18:35-18:44 -> next-open reversal; R = -sign(V_sig)*ret/sigma20.
    M3  futures expiry/roll: front-switch day basis old/new -> convergence of
        the old contract to settlement; R = -sign(b)*ret_conv/sigma20.

Each mechanism reports:
    - coverage (files/days/events, segmentation train/val/test);
    - main stats: day-clustered z (t-stat of the per-day mean-R series),
      95% CI via day-block bootstrap (B=2000, rng_seed), hit, naive t;
    - by-year / per-name (M2) / per-family (M3) splits;
    - corr(Mx, M1) over common days (M1 daily series from the frozen F0 ev
      frame); contract gate `z >= 0.4` AND `|corr| <= 0.3`
      (plan "."3 kill / "8-F6); mecha nism closed by number otherwise.

Persists the event frames under ``data/processed/ff_f6/<run_id>/`` for the F1
reuse.  Determinism contract: the only RNG is the seeded day-block bootstrap;
two runs give a byte-identical payload modulo run_id/git_sha/generated_utc;
``payload_sha256`` is the stable fingerprint for the A1 byte-repro.

Audit: test days are read as an exclusion mask only
(``n_test_events_read_but_never_used``, ``n_test_events_in_aggregates=0``).

Run ONLY through ``scripts/run.ps1`` (PATH 'python' is a foreign venv):
    .\\scripts\\run.ps1 scripts\\ff_f6.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_robot.data.ff_mechanisms import (
    FF6Config,
    FF6_VERSION,
    build_m2_events,
    build_m3_events,
    by_year_report,
    corr_with_m1,
    day_block_ci,
    day_cluster_z,
    day_segment_map,
    daily_mean_series,
    mechanism_gate,
    naive_report,
    segment_events,
)
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha, sha256_file

_VOLATILE = {"run_id", "git_sha", "generated_utc", "payload_sha256", "frames"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="F6 forced-flow passports M2/M3")
    ap.add_argument("--config", default="configs/ff_mechanisms.yaml")
    ap.add_argument("--report", default=None,
                    help="output JSON report; default reports/ff-F6-M2M3-<run_id>.json")
    ap.add_argument("--data-root", default="data/processed/ff_f6",
                    help="persist root for the F6 frames (per run_id)")
    return ap.parse_args()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def stable_payload_sha(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k not in _VOLATILE}
    blob = json.dumps(core, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# per-mechanism section builders
# ---------------------------------------------------------------------------
def build_m2_section(events: "pd.DataFrame", seg_map: dict,
                     cfg_m2, shared, m1_daily) -> tuple[dict, dict]:
    """Returns (m2_section, m2_audit)."""
    ev, audit = segment_events(events, seg_map, "day")
    tv = ev[ev["segment"].isin(["train", "val"])].copy()
    tv = tv[tv["R"].notna()].reset_index(drop=True)
    z = day_cluster_z(tv, "R")
    ci = day_block_ci(tv, "R", seed=shared.rng_seed, b=shared.bootstrap_b)
    nr = naive_report(tv, "R")
    by_year = by_year_report(tv, "R")
    n_names = int(tv["name"].nunique()) if not tv.empty else 0
    signed_share = tv["signed_share"].dropna()
    signed_share_report = {
        "mean": round(float(signed_share.mean()), 4) if len(signed_share) else None,
        "median": round(float(signed_share.median()), 4) if len(signed_share) else None,
    }
    top_names = {
        k: {"count": int(v["count"]), "mean": round(float(v["mean"]), 4)}
        for k, v in (tv.groupby("name")["R"].agg(["count", "mean"])
                     .sort_values("count", ascending=False).head(10)
                     .to_dict("index").items())
    }
    m_daily = daily_mean_series(tv, "R")
    c = corr_with_m1(m_daily, m1_daily)
    gate = mechanism_gate(z["z"], c["corr"], z_gate=shared.z_gate,
                          corr_gate=shared.corr_gate)
    section = {
        "verdict": "PASS" if gate["pass"] else "FAIL",
        "gate": gate,
        "stats": {"z": z["z"], "n": int(len(tv)), "n_days": z["n_days"],
                  "mean": nr["mean"], "hit": nr["hit"], "naive_t": nr["naive_t"],
                  "ci95": ci["ci95"], "lb": ci["lb"]},
        "signed_share": signed_share_report,
        "by_year": by_year,
        "n_names": n_names,
        "top_names": top_names,
        "corr_m1": c,
    }
    return section, audit


def build_m3_section(events, seg_map, cfg_m3, shared, m1_daily):
    ev, audit = segment_events(events, seg_map, "day")
    tv = ev[ev["segment"].isin(["train", "val"])].copy()
    tv = tv[tv["R"].notna()].reset_index(drop=True)
    z = day_cluster_z(tv, "R")
    ci = day_block_ci(tv, "R", seed=shared.rng_seed, b=shared.bootstrap_b)
    nr = naive_report(tv, "R")
    by_year = by_year_report(tv, "R")
    b_fin = tv["b"].dropna()
    basis_report = {
        "n_pos": int((b_fin > 0).sum()),
        "n_neg": int((b_fin < 0).sum()),
        "mean_abs_b": round(float(b_fin.abs().mean()), 6) if len(b_fin) else None,
        "p05_abs_b": round(float(b_fin.abs().quantile(0.05)), 6) if len(b_fin) else None,
        "p95_abs_b": round(float(b_fin.abs().quantile(0.95)), 6) if len(b_fin) else None,
    }
    n_fam = int(tv["asset"].nunique()) if not tv.empty else 0
    by_family = {
        k: {"count": int(v["count"]), "mean": round(float(v["mean"]), 4)}
        for k, v in tv.groupby("asset")["R"].agg(["count", "mean"])
                       .to_dict("index").items()
    }
    m_daily = daily_mean_series(tv, "R")
    c = corr_with_m1(m_daily, m1_daily)
    gate = mechanism_gate(z["z"], c["corr"], z_gate=shared.z_gate,
                          corr_gate=shared.corr_gate)
    section = {
        "verdict": "PASS" if gate["pass"] else "FAIL",
        "gate": gate,
        "stats": {"z": z["z"], "n": int(len(tv)), "n_days": z["n_days"],
                  "mean": nr["mean"], "hit": nr["hit"], "naive_t": nr["naive_t"],
                  "ci95": ci["ci95"], "lb": ci["lb"]},
        "basis": basis_report,
        "by_year": by_year,
        "n_families": n_fam,
        "by_family": by_family,
        "corr_m1": c,
    }
    return section, audit


def m1_daily_series(m1_ev_path: str) -> "pd.DataFrame":
    """M1 (dividend ex-date) daily mean-R series from the frozen F0 ev frame."""
    import pandas as pd
    df = pd.read_parquet(m1_ev_path, columns=["d_ex", "R", "seg"])
    df = df[df["seg"].isin(["train", "val"])]
    return daily_mean_series(
        df.rename(columns={"d_ex": "day"}), "R", "day")


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def write_md(path: Path, p: dict) -> None:
    L: list[str] = [f"# F6 forced-flow passports M2/M3 — {p['run_id']}", "",
                    f"- **verdict**: `{p['verdict']}`",
                    f"- **ledger_version**: `{p['ledger_version']}`",
                    f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
                    f"- **GPU**: {p['gpu']} (F6 is CPU numpy/pandas)",
                    f"- **payload_sha256** `{p['payload_sha256']}`", ""]

    cov = p["coverage"]
    L += ["## Покрытие",
          f"- M2: files={cov['m2']['n_files']}, events_before_seg="
          f"{cov['m2']['n_event_rows_before_seg']}, names_with_events="
          f"{cov['m2']['n_names_with_events']}",
          f"- M3: switches_total={cov['m3']['n_switch_events_total']}, "
          f"events_before_seg={cov['m3']['n_event_rows_before_seg']}, "
          f"families_with_events={cov['m3']['n_families_with_events']}", ""]

    ab = p["audit_bits"]
    L += ["## Audit (test читается только маской)",
          f"- n_test_events_read_but_never_used = {ab['n_test_events_read_but_never_used']}",
          f"- n_test_events_in_aggregates = {ab['n_test_events_in_aggregates']}", ""]

    m2 = p["m2"]
    L += ["## M2 — аукцион закрытия 18:45 (дисбаланс → next-open реверс)",
          f"- verdict **{m2['verdict']}**; gate {m2['gate']}",
          f"- sample train/val n={m2['stats']['n']} (days {m2['stats']['n_days']})",
          f"- **z = {m2['stats']['z']}** (mean {m2['stats']['mean']} R, "
          f"hit {m2['stats']['hit']}, naive_t {m2['stats']['naive_t']})",
          f"- CI95 {m2['stats']['ci95']} (LB {m2['stats']['lb']})",
          f"- signed_share {m2['signed_share']}; names {m2['n_names']}",
          f"- corr(M2, M1) {m2['corr_m1']}",
          f"- by_year {m2['by_year']}", ""]

    m3 = p["m3"]
    L += ["## M3 — экспирация/ролл фьючерсов (базис → сходимость)",
          f"- verdict **{m3['verdict']}**; gate {m3['gate']}",
          f"- sample train/val n={m3['stats']['n']} (days {m3['stats']['n_days']})",
          f"- **z = {m3['stats']['z']}** (mean {m3['stats']['mean']} R, "
          f"hit {m3['stats']['hit']}, naive_t {m3['stats']['naive_t']})",
          f"- CI95 {m3['stats']['ci95']} (LB {m3['stats']['lb']})",
          f"- basis {m3['basis']}; families {m3['n_families']}",
          f"- corr(M3, M1) {m3['corr_m1']}",
          f"- by_year {m3['by_year']}", ""]

    L += ["## Артефакты"]
    for name, meta in p.get("frames", {}).items():
        L.append(f"- {name}.parquet: `{meta['path']}` (sha {meta['sha256'][:16]}, "
                 f"rows {meta['rows']})")
    path.write_text("\n".join(L), encoding="utf-8")


def write_mechanism_md(path: Path, tag: str, p: dict, key: str) -> None:
    sec = p[key]
    L: list[str] = [
        f"# F6 — {tag} (механизм) — {p['run_id']}",
        "",
        f"- **verdict**: `{sec['verdict']}`",
        f"- **z = {sec['stats']['z']}** (n {sec['stats']['n']}, "
        f"days {sec['stats']['n_days']}, mean {sec['stats']['mean']} R, "
        f"hit {sec['stats']['hit']})",
        f"- CI95 {sec['stats']['ci95']} (LB {sec['stats']['lb']})",
        f"- corr(M1) {sec['corr_m1']}",
        f"- by_year {sec['by_year']}",
        f"- гейт: {sec['gate']}",
        "",
        f"Полный машинный отчёт: `reports/ff-F6-M2M3-{p['run_id']}.json` "
        f"(payload_sha256 `{p['payload_sha256'][:16]}`).",
    ]
    path.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def print_summary(p: dict) -> None:
    m2, m3 = p["m2"], p["m3"]
    print(f"F6 {p['ledger_version']} run_id={p['run_id']} gpu={p['gpu']}")
    print(f"M2: n {m2['stats']['n']} z {m2['stats']['z']} "
          f"mean {m2['stats']['mean']} hit {m2['stats']['hit']} "
          f"corr_m1 {m2['corr_m1']['corr']} -> {m2['verdict']}")
    print(f"M3: n {m3['stats']['n']} z {m3['stats']['z']} "
          f"mean {m3['stats']['mean']} hit {m3['stats']['hit']} "
          f"corr_m1 {m3['corr_m1']['corr']} -> {m3['verdict']}")
    print(f"audit: test_read_never_used={p['audit_bits']['n_test_events_read_but_never_used']}, "
          f"test_in_aggregates={p['audit_bits']['n_test_events_in_aggregates']}")
    print(f"verdict={p['verdict']}  payload_sha256={p['payload_sha256'][:16]}")


def main() -> None:
    args = parse_args()
    cfg = FF6Config.from_yaml(args.config)

    root = PROJECT_ROOT
    seg_map = day_segment_map(root / cfg.shared.panel)
    m1_daily = m1_daily_series(str(root / cfg.shared.m1_ev_path))

    ev_m2, stats_m2 = build_m2_events(cfg.m2, cfg.shared)
    ev_m3, stats_m3 = build_m3_events(cfg.m3, cfg.shared)

    m2_sec, m2_audit = build_m2_section(ev_m2, seg_map, cfg.m2,
                                        cfg.shared, m1_daily)
    m3_sec, m3_audit = build_m3_section(ev_m3, seg_map, cfg.m3,
                                        cfg.shared, m1_daily)

    run_id = make_run_id()
    out_dir = root / args.data_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    def _seg(ev):
        e, _ = segment_events(ev, seg_map, "day")
        return e

    _e2 = _seg(ev_m2)
    _e3 = _seg(ev_m3)
    _t2 = _e2[_e2["segment"].isin(["train", "val"])].reset_index(drop=True)
    _t3 = _e3[_e3["segment"].isin(["train", "val"])].reset_index(drop=True)
    frame_meta: dict[str, dict] = {}
    for name, df in (("m2_events", _e2), ("m2_tv", _t2),
                     ("m3_events", _e3), ("m3_tv", _t3)):
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        frame_meta[name] = {
            "path": path.as_posix(),
            "sha256": sha256_bytes(path.read_bytes()),
            "rows": int(len(df)),
        }

    git_sha = repo_git_sha()
    now = datetime.now(timezone.utc).isoformat()
    payload: dict = {
        "run_id": run_id,
        "git_sha": git_sha,
        "generated_utc": now,
        "ledger_version": FF6_VERSION,
        "gpu": "CPU",
        "configs": {"shared": cfg.shared.model_dump(),
                    "m2": cfg.m2.model_dump(), "m3": cfg.m3.model_dump()},
        "coverage": {"m2": stats_m2, "m3": stats_m3},
        "m2": m2_sec,
        "m3": m3_sec,
        "audit_bits": {
            "n_test_events_read_but_never_used":
                m2_audit["n_test_read"] + m3_audit["n_test_read"],
            "n_test_events_in_aggregates":
                m2_audit["n_test_events_in_aggregates"]
                + m3_audit["n_test_events_in_aggregates"],
        },
        "verdict": f"M2-{m2_sec['verdict']} / M3-{m3_sec['verdict']}",
        "frames": frame_meta,
    }
    payload["payload_sha256"] = stable_payload_sha(payload)

    rpt = root / (args.report or f"reports/ff-F6-M2M3-{run_id}.json")
    rpt.parent.mkdir(parents=True, exist_ok=True)
    md_dir = rpt.parent
    rpt.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    write_md(rpt.with_suffix(".md"), payload)
    for tag, key, nm in (("M2", "m2", "ff-F6-M2"), ("M3", "m3", "ff-F6-M3")):
        json_path = md_dir / f"{nm}-{run_id}.json"
        json_path.write_text(
            json.dumps({
                "run_id": run_id, "git_sha": git_sha,
                "generated_utc": now, "ledger_version": FF6_VERSION,
                "tag": tag, "verdict": payload[key]["verdict"],
                "gate": payload[key]["gate"],
                "stats": payload[key]["stats"],
                "corr_m1": payload[key]["corr_m1"],
                "payload_sha256": payload["payload_sha256"],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        write_mechanism_md(md_dir / f"{nm}-{run_id}.md", tag, payload, key)

    man = {
        "run_id": run_id,
        "git_sha": git_sha,
        "generated_utc": now,
        "ledger_version": FF6_VERSION,
        "gpu": "CPU",
        "verdict": payload["verdict"],
        "payload_sha256": payload["payload_sha256"],
        "frames": {k: v["sha256"] for k, v in frame_meta.items()},
        "inputs": {"panel": cfg.shared.panel, "m1_ev": cfg.shared.m1_ev_path,
                   "m2": cfg.m2.model_dump(), "m3": cfg.m3.model_dump()},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary(payload)
    print(f"report -> {rpt}  (verdict={payload['verdict']}, "
          f"payload_sha {payload['payload_sha256'][:16]})")
    print(f"frames -> {out_dir.as_posix()}")


if __name__ == "__main__":
    main()
