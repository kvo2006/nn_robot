"""E2 LP-Event-Net CLI (PLAN-20261210h, wave E2).

Stages:
  * ``dataset`` — build the event dataset (frozen inputs only, no RNG) and
    persist ``data/processed/events_e2/<run>/`` + report
    ``reports/event-ev-dataset-<run>.*``.  Verifies E0/E1 anchors.
  * ``train``   — LightGBM baseline + LP-Event-Net on CUDA (5 seeds, purged
    CPCV K=5), OOF evaluation, gate verdict, placebo.  (added by the model
    wave; see ``src/nn_robot/models/event_ev.py``).

Determinism (dataset): no RNG; byte-stable payload sha256 across runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nn_robot.data.event_ev_dataset import (  # noqa: E402
    EventEvDatasetConfig, build_event_ev_dataset,
)
from nn_robot.models.event_ev import (  # noqa: E402
    DEFAULT_EVENT_EV_YAML as MODEL_YAML, EventEvModelConfig, run_event_ev,
)


def cmd_dataset(args: argparse.Namespace) -> int:
    cfg = EventEvDatasetConfig.from_yaml(args.config)
    report = build_event_ev_dataset(cfg, run_id=args.run_id,
                                    out_root=args.out_root)
    rid = report["run_id"]
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    base = reports_dir / f"event-ev-dataset-{rid}"
    base.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    md = render_md(report)
    base.with_suffix(".md").write_text(md, encoding="utf-8")
    print(f"[event-ev] dataset {rid}: n_trainval "
          f"{report['n_trainval']} | blind {report['blind_anchor_same_engine']}")
    print(f"[event-ev] parquet sha256 {report['payload_sha256']}")
    print(f"[event-ev] report {base}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """LP-Event-Net + LightGBM baseline: OOF, gate, placebo (pre-reg T-10)."""
    cfg = EventEvModelConfig.from_yaml(args.config)
    print(f"[event-ev] model cfg: dataset_run={cfg.dataset_run} "
          f"device={cfg.device} folds={cfg.cv.n_folds} "
          f"seeds={list(cfg.seeds)} purge={cfg.cv.purge_days}")
    report = run_event_ev(cfg)
    rid = report["run_id"]
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    base = reports_dir / f"event-ev-model-{rid}"
    base.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    base.with_suffix(".md").write_text(render_model_md(report),
                                       encoding="utf-8")

    ch = report.get("chosen")
    m = report.get("chosen_metrics") or {}
    g = report.get("chosen_gate") or {}
    print(f"[event-ev] train {rid}: chosen={ch} "
          f"n={m.get('n')} hit={m.get('hit')} EV={m.get('ev')} "
          f"ECE={m.get('ece')} CI_LB={m.get('ci_lb')}")
    print(f"[event-ev] gate bits={g.get('bits')} "
          f"verdict={g.get('verdict')} kill={report.get('kill_triggered')}")
    for k, c in (report.get("configs") or {}).items():
        cm = c.get("metrics") or {}
        lb = c.get("lgbm") or {}
        lgm = lb.get("metrics") or {}
        print(f"  {k}: net n={cm.get('n')} hit={cm.get('hit')} "
              f"EV={cm.get('ev')} blind={c.get('blind_ev')} | "
              f"lgbm n={lgm.get('n')} EV={lgm.get('ev')}")
    print(f"[event-ev] report {base}.{{json,md}}")
    return 0


def render_model_md(report: dict) -> str:
    rows = []
    for k, c in report["configs"].items():
        m = c["metrics"]
        pl = c["placebo"]
        lb = c["lgbm"]
        lm = lb["metrics"]
        rows.append(
            f"| `{k}` | n {m['n']} | hit {m['hit']} | EV {m['ev']} "
            f"| ECE {m['ece']} | CI_LB {m['ci_lb']} | blind {c['blind_ev']} "
            f"| placebo {pl['real_hit']}/{pl['q99']} | "
            f"lgbm n{lm['n']} EV{lm['ev']} | {c['gate']['verdict']} |")
    g = report["chosen_gate"]
    m = report["chosen_metrics"]
    return ("# E2 LP-Event-Net (OOF)\n\n"
            f"- run_id: `{report['run_id']}` (git {report['git_sha']})\n"
            f"- model_version: {report['model_version']}\n"
            f"- dataset_run: {report['dataset_run']}\n"
            f"- kernel: {report['kernel']}\n"
            f"- kill_ev_low: {report['kill_ev_low']}; kill_triggered: "
            f"{report.get('kill_triggered')}\n\n"
            f"## Chosen config: `{report['chosen']}`\n\n"
            f"- n {m['n']} | hit {m['hit']} | EV {m['ev']} | "
            f"ECE {m['ece']} | CI LB {m['ci_lb']}\n"
            f"- gate bits {g['bits']} → **verdict {g['verdict']}**\n"
            f"- placebo {report['chosen_placebo']}\n\n"
            "## Все 20 конфигов (нет post-hoc re-выбора)\n\n"
            "| config | n | hit | EV | ECE | CI_LB | blind | "
            "placebo real/q99 | lgbm | verdict |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows)
            + "\n")


def render_md(report: dict) -> str:
    blind = report["blind_anchor_same_engine"]
    rows = "\n".join(
        f"| `{k}` | {v['n']} | {v['EV']} | {v['hit']} | "
        f"{v.get('R_train')} | {v.get('R_val')} |"
        for k, v in blind.items())
    return ("# E2 event dataset\n\n"
            f"- run_id: `{report['run_id']}` (git {report['git_sha']})\n"
            f"- version: {report['version']}\n"
            f"- payload sha256: `{report['payload_sha256']}`\n"
            f"- n_trainval: {report['n_trainval']} "
            f"(seg {report['seg_counts']})\n"
            f"- n_costed: {report['n_costed']} / "
            f"n_costed+entry: {report['n_costed_entry']}\n\n"
            "## Слепой anchor (тот же движок first-passage, все costed)\n\n"
            "| combo | n | EV (net R) | hit | R_train | R_val |\n"
            "|---|---|---|---|---|---|\n" + rows + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E2 LP-Event-Net")
    sub = p.add_subparsers(dest="stage", required=True)

    d = sub.add_parser("dataset", help="build E2 event dataset")
    d.add_argument("--config", default="configs/event_ev.yaml")
    d.add_argument("--run-id", default=None)
    d.add_argument("--out-root", default=None)
    d.set_defaults(func=cmd_dataset)

    t = sub.add_parser("train", help="LP-Event-Net + LightGBM baseline (CUDA)")
    t.add_argument("--config", default="configs/event_ev.yaml")
    t.set_defaults(func=cmd_train)

    # train stage registered by the model wave
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
