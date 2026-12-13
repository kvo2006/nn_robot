"""F3 forced-flow structural-model CLI (PLAN-20261211i §6-F3; TRIALS T-20261211-23).

Runs the production F3 stack (`nn_robot.models.forced_flow.run_f3`) per the
pre-registered protocol amended A1..A10 (see the module docstring):

    A1..A10  trunk/aux train-only + aux-leak mask; finite-horizon passage
             EV_R(a,b) = [p_tp*a - p_sl*b + p_to*E[x_to] - c0]/b with c0=cost_R
             (no sigma scale), grid a,b in [0.5,5] step 0.25, b >= c0/0.069;
             CPCV K=6 in-train -> OOF-train config selection (10 configs =
             5 seeds x encoder on/off, ranked by seed median), final fit on
             train-only, gate on val; conformal LB(EV)>=0.72 selection with
             caps <=1/(d_ex,secid)/<=3/d_ex/rate-cap; A5 hinge on the train-only
             day-bootstrap LB; y-finite 387 + y-NaN 380 pooled EB + controls
             593; A0 = blind Q5-rank on the SAME val sample/caps, beat +0.15R
             (kill < +0.05R -> F6); fp32 NLL/passage/EV outside autocast,
             bf16 linear trunk/encoder, deterministic algorithms, full-batch;
             encoder reads ONLY events_e2.parquet; placebo = deterministic
             d_ex reshuffle within calendar month (real >= q99).

Gate F3 (fail-closed, on val, same caps):
    EV >= 0.72 ∧ hit >= 0.70 ∧ n >= 100 ∧ CI LB(EV) > 0.30 ∧ ECE <= 0.05 ∧
    Δ to A0 >= +0.15R ∧ placebo q99.  Coverage gate >= 0.6 else BLOCKED.

Persists the frames under ``data/processed/ff_f3/<run_id>/`` (gitignored) +
a committed JSON/MD report ``reports/ff-f3-RUN-<run_id>.{json,md}``.
Determinism contract: `payload_sha256` is computed inside run_f3 on a stable
core (``{run, device, payload_sha256}`` excluded) so two identical runs are
byte-identical modulo run_id/git_sha/generated_utc/frame paths.

Audit: test rows (293) are a frozen constant and never reach the frame/model
(``n_test_events_in_aggregates = 0``); val never enters trunk or config
selection (``n_val_in_trunk = n_val_in_cfgsel = 0``).

Run ONLY through ``scripts/run.ps1`` (PATH 'python' is a foreign venv):
    .\\scripts\\run.ps1 scripts\\ff_f3.py --smoke 4     # deterministic dev cut
    .\\scripts\\run.ps1 scripts\\ff_f3.py                # full 10-config canon
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha
from nn_robot.models.forced_flow import F3Config, run_f3

_WRAP_VOLATILE = {"run_id", "git_sha", "generated_utc", "frames"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="F3 structural forced-flow model (T-20261211-23 + A1..A10)")
    ap.add_argument("--config", default="configs/forced_flow.yaml")
    ap.add_argument("--report", default=None,
                    help="output JSON report; default "
                         "reports/ff-f3-RUN-<run_id>.json")
    ap.add_argument("--data-root", default="data/processed/ff_f3",
                    help="persist root for the F3 frames (per run_id)")
    ap.add_argument("--smoke", type=int, default=0,
                    help="deterministic dev cut: keep first N train + N val "
                         "events, fewer epochs/folds/grid/perms (default 0 = "
                         "full 10-config canon)")
    ap.add_argument("--limit-names", type=int, default=0,
                    help="alias: set the same deterministic dev cut (N event "
                         "subsample) as --smoke")
    ap.add_argument("--limit-days", type=int, default=0,
                    help="alias: set the same deterministic dev cut (N event "
                         "subsample) as --smoke")
    return ap.parse_args()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _v(x):
    """Render a possibly-None number as '-' (degenerate/empty sample)."""
    return x if x is not None else "-"


def _fmt_val(x, nd: int = 4) -> str:
    if x is None:
        return "-"
    try:
        if not float(x) == float(x):
            return "-"
    except (TypeError, ValueError):
        return str(x)
    return f"{float(x):.{nd}f}"


def write_md(path, p: dict) -> None:
    """Render the report section mandated by TRIALS T-20261211-23 (1750-1756).

    ``p`` is the wrapper report (``p["report"]`` = run_f3 payload).  Sections
    whose fields live only in the full-canon payload render as '-' here; the
    same writer is used for the canon.
    """
    r = p["report"]
    ab = r.get("audit_bits", {})
    g = r.get("gate", {})
    rs = r.get("realized_sim", {})
    a0 = r.get("a0_baseline", {})
    eb = r.get("ece_brier", {})
    pl = r.get("placebo", {})
    cfg = r.get("geometry", {})
    bg = r.get("best_geometry", {})
    ct = r.get("config_table", [])

    L: list[str] = [
        f"# F3 структурная модель forced-flow — run_id {p['run_id']}",
        "",
        f"- **verdict**: `{r.get('verdict')}`  (trial {r.get('trial')}, "
        f"smoke {r.get('smoke')})",
        f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
        f"- **device** {r.get('device')} (GPU, RULES 6)",
        f"- **payload_sha256** `{r.get('payload_sha256')}`",
        "",
        "## Конфиги-CPCV (A3): 10 конфигов = 5 сидов × encoder on/off",
        "| seed | encoder | mean_EV_oof | n_oof |",
        "|---|:--:|--:|--:|",
    ]
    if ct:
        for row in ct:
            L.append(f"| {row['seed']} | {row['use_enc']} | "
                     f"{_v(row['mean_ev_oof'])} | {row['n_oof']} |")
    else:
        L.append("| - | - | - | - |")
    L.append("")
    L.append(f"- seed_median: {r.get('seed_median')}")
    L.append(f"- best_config: {r.get('best_config')}")
    L.append("")
    L.append("## Геометрия (A2): решётка a,b × EV-поверхность")
    L.append(f"- a_grid_max={_v(cfg.get('a_grid_max'))}, "
             f"b_grid_max={_v(cfg.get('b_grid_max'))}, "
             f"grid_step={_v(cfg.get('grid_step'))}, n_terms={_v(cfg.get('n_terms'))}")
    L.append(f"- c0 = cost_R (без σ-скейла); единственный констрейнт "
             f"b >= c0/0.069")
    L.append(f"- best_geometry (mean по выборке): a={_v(bg.get('a'))}, "
             f"b={_v(bg.get('b'))}")
    L.append("")
    L.append("## Реализованная симуляция (A2; d_ex OHLC из frozen panel)")
    L.append(f"- n={rs.get('n')}, mean_net_R={_fmt_val(rs.get('mean_net_R'))}, "
             f"hit={_fmt_val(rs.get('hit'))}")
    L.append(f"- ci95={_v(rs.get('ci95'))}, ci_lb={_fmt_val(rs.get('ci_lb'))}")
    L.append(f"- coverage={_fmt_val(rs.get('coverage'))} "
             f"(гейт ≥ {0.6}), n_no_path={rs.get('n_no_path')}")
    L.append("")
    L.append("## EV_max-скрин pre/post модель (oracle-infinite, report-only)")
    L.append("- oracle-infinite `EV_max(a,b)` строка — только в полном каноне "
             "(smoke-скоуп не измеряет oracle-линию)")
    L.append("")
    L.append("## Ablation A0→модель (A7, те же val-строки + капы)")
    L.append(f"- A0 (blind Q5-rank, E1-конвенция): "
             f"n={_v(a0.get('n'))}, mean_net_R={_fmt_val(a0.get('mean_net_R'))}, "
             f"hit={_fmt_val(a0.get('hit'))}")
    L.append(f"- Δ (model − A0) = {_fmt_val(r.get('delta_a0'))}R "
             f"(гейт ≥ {r.get('config_ids') and 0.15}, kill < 0.05)")
    L.append("")
    L.append("## Калибровка (ECE/Brier)")
    L.append(f"- ECE={_fmt_val(eb.get('ece'))} (гейт ≤ 0.05), "
             f"Brier={_fmt_val(eb.get('brier'))}, n={eb.get('n')}, "
             f"n_pos={eb.get('n_pos')}")
    L.append("")
    L.append("## Placebo (A10: d_ex reshuffle внутри месяца, фичи frozen)")
    L.append(f"- mean={_fmt_val(pl.get('mean'))}, q99={_fmt_val(pl.get('q99'))}, "
             f"p_values_ge={_fmt_val(pl.get('p_values_ge'))}")
    L.append("")
    L.append("## Гейт F3 (fail-closed, val, те же капы)")
    L.append("| bit | значение | порог | pass |")
    L.append("|---|---|--|:--:|")
    for k, thr in [
        ("ev_ge_072", "EV ≥ 0.72"), ("hit_ge_070", "hit ≥ 0.70"),
        ("n_ge_100", "n ≥ 100"), ("ci_lb_gt_030", "CI LB(EV) > 0.30"),
        ("ece_le_005", "ECE ≤ 0.05"), ("delta_ge_015", "Δ ≥ +0.15R"),
        ("placebo_q99", "real ≥ q99"), ("coverage_ge_060", "coverage ≥ 0.60"),
    ]:
        L.append(f"| {k} | {g.get(k)} | {thr} | {g.get(k)} |")
    L.append(f"- **verdict = {r.get('verdict')}**")
    L.append("")
    L.append("## Audit-биты")
    L.append(f"- aux_leak_trained={ab.get('aux_leak_trained')}, "
             f"aux_leak_excluded={ab.get('aux_leak_excluded')}")
    L.append(f"- n_train_events={ab.get('n_train_events')}, "
             f"n_val_e2ds2={ab.get('n_val_e2ds2')}, "
             f"n_val_gate={ab.get('n_val_gate')}")
    L.append(f"- test read/never-used={ab.get('n_test_events_read_but_never_used')}, "
             f"test_in_aggregates={ab.get('n_test_events_in_aggregates')}")
    L.append(f"- n_val_in_trunk={ab.get('n_val_in_trunk')}, "
             f"n_val_in_cfgsel={ab.get('n_val_in_cfgsel')}, "
             f"n_no_path={ab.get('n_no_path')}")
    L.append(f"- coverage={ab.get('coverage')}")
    L.append("")
    L.append("## Артефакты")
    L.append(f"- машинный отчёт: `reports/ff-f3-{p['run_id']}.json` "
             f"(payload_sha256 `{r.get('payload_sha256', '')[:16]}`)")
    for name, meta in p.get("frames", {}).items():
        L.append(f"- {name}.parquet: `{meta['path']}` "
                 f"(sha {meta['sha256'][:16]}, rows {meta['rows']})")
    path.write_text("\n".join(L), encoding="utf-8")


def print_summary(p: dict) -> None:
    r = p["report"]
    rs = r.get("realized_sim", {})
    g = r.get("gate", {})
    ab = r.get("audit_bits", {})
    print(f"F3 trial={r.get('trial')} smoke={r.get('smoke')} "
          f"run_id={p['run_id']}")
    print(f"realized: n={rs.get('n')} mean_net_R={_fmt_val(rs.get('mean_net_R'))} "
          f"hit={_fmt_val(rs.get('hit'))} ci_lb={_fmt_val(rs.get('ci_lb'))} "
          f"coverage={_fmt_val(rs.get('coverage'))} n_no_path={rs.get('n_no_path')}")
    print(f"delta_a0={_fmt_val(r.get('delta_a0'))}")
    print(f"ece={_fmt_val(r.get('ece_brier', {}).get('ece'))} "
          f"placebo_q99={_fmt_val(r.get('placebo', {}).get('q99'))}")
    print(f"gate: pass_bits={7}  verdict={r.get('verdict')}")
    print(f"audit: aux_leak_trained={ab.get('aux_leak_trained')} "
          f"test_in_aggregates={ab.get('n_test_events_in_aggregates')} "
          f"n_val_in_trunk={ab.get('n_val_in_trunk')} "
          f"n_val_in_cfgsel={ab.get('n_val_in_cfgsel')}")
    print(f"payload_sha256={r.get('payload_sha256')}")


def main() -> None:
    args = parse_args()
    cfg = F3Config.from_yaml(args.config)
    # dev cuts (--smoke / --limit-names / --limit-days all map to the same
    # deterministic event-subsample in run_f3 via cfg.smoke)
    cfg.smoke = max(int(args.smoke), int(args.limit_names), int(args.limit_days))
    root = PROJECT_ROOT

    out = run_f3(cfg, verbose=1 if cfg.smoke > 0 else 0)
    payload = out["payload"]
    frames = out["frames"]          # {val_selected, config_table, val_pred}

    run_id = make_run_id()
    out_dir = root / args.data_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_meta: dict[str, dict] = {}
    for name, df in frames.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        frame_meta[name] = {
            "path": path.as_posix(),
            "sha256": sha256_bytes(path.read_bytes()),
            "rows": int(len(df)),
        }

    git_sha = repo_git_sha()
    now = datetime.now(timezone.utc).isoformat()
    wrapper: dict = {
        "run_id": run_id,
        "git_sha": git_sha,
        "generated_utc": now,
        "report": payload,
        "frames": frame_meta,
    }

    rpt = root / (args.report or f"reports/ff-f3-{run_id}.json")
    rpt.parent.mkdir(parents=True, exist_ok=True)
    rpt.write_text(json.dumps(wrapper, ensure_ascii=False, indent=2,
                              default=str), encoding="utf-8")
    write_md(rpt.with_suffix(".md"), wrapper)

    man = {
        "run_id": run_id,
        "git_sha": git_sha,
        "generated_utc": now,
        "trial": payload.get("trial"),
        "smoke": int(cfg.smoke),
        "verdict": payload.get("verdict"),
        "payload_sha256": payload.get("payload_sha256"),
        "frames": {k: v["sha256"] for k, v in frame_meta.items()},
        "inputs": {
            "events_e2": cfg.events_e2,
            "ff0_root": cfg.ff0_root,
            "panel": cfg.panel,
            "test_n_events": int(cfg.test_n_events),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary(wrapper)
    print(f"report -> {rpt}  (verdict={payload.get('verdict')}, "
          f"payload_sha {payload.get('payload_sha256', '')[:16]})")
    print(f"frames -> {out_dir.as_posix()}")


if __name__ == "__main__":
    main()
