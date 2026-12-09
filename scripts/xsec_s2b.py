"""S2b CLI: веер семейных широких сигналов для судьи-квадруплета (PLAN-20261208e S2b).

Pre-registration: ``docs/experiments/TRIALS.md`` T-20261208-13 (конструкции
зафиксированы ДО любых прогонов судьи; N_trials = 6 тестируемых сигналов).

Тестируемые сигналы (F1b BLOCKED-for-data, F2/F3/F5b infeasible-by-coverage):
    F1a ``size``     = ln(ISSUESIZE)                      (кросс-секционный тильт)
    F4a ``flow``     = z20(signed_value/sum(value))        (знаковый объём из 1m, 2019+)
    F4b ``oc``       = z20((close-open)/(high-low))        (high<=low -> NaN)
    F4c ``vwapdev``  = z20(close/waprice-1)                (waprice<=0 -> NaN)
    F5a ``rateb``    = z126(beta к dRGBITR, 126д, PIT<=D-1) (2019+)
    F6a ``monthend`` = we_d * z20(ret5)                    (we_d=1 в последние 3 торг. дня месяца)

done_when (в ОБОИХ сегментах train И val): rank-IC>=0.02; монотонность>=+0.3;
gross>=+2 bps/день; net-Sharpe>=0.25; no_flip (см. `no_flip`); знак IC в каждом
году с >=30 IC-днями > 0 (годы <30 - coverage-hole, документируется).  Помимо
6 индивидуальных PASS: попарный |corr|<=0.3 (Пирсон посуточного gross, общие
активные train-дни, включая базу lowturn) и ΣIR²=Σ(net_sharpe_mo_val)² по
компонентам с netSh>=0.25 >= 0.676.  Финальный вердикт PASS только при всех трёх;
при FAIL - ceiling: какие биты у каждого сигнала + лучший partial-набор
(максимальное ортогональное подмножество PASS-сигналов с его ΣIR²).

Determinism: без RNG; два прогона с одинаковым входом дают байт-идентичный
``payload`` modulo run_id/git_sha/generated_utc (``payload_sha256`` считатся по
стабильному срезу).  test не читается (hard-mask в ``evaluate_signal``),
audit-бит ``n_test_days_read_but_never_used``.  F1a: первый прогон тянет
ISSUESIZE с ISS в ``data/raw/iss_securities/RUN-<run_id>/`` (+ manifest);
последующие прогоны переиспользуют кеш (байт-детерминизм между прогонами).

Usage:
    .\\scripts\\run.ps1 scripts\\xsec_s2b.py --report reports/ic-first-S2-<run>.json
    $env:PYTHONPATH='src'; .\\.venv\\Scripts\\python.exe scripts\\xsec_s2b.py
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.ingest import make_run_id
from nn_robot.data.moex_iss import MoexIssClient
from nn_robot.data.transport import repo_git_sha, write_manifest
from nn_robot.data.xsec_eval import (XsecJudgeConfig, build_book,
                                     build_judge_frames, evaluate_signal,
                                     load_panel, lowturn_signal, wide)
from nn_robot.data.xsec_families import (MONTH_END_DAYS, RATEB_MIN_PERIODS,
                                         RATEB_WINDOW, RATEB_Z_MIN,
                                         RATEB_Z_WINDOW, signal_pass_bits,
                                         sum_ir2, daily_gross)

TRIAL = "T-20261208-13"
SIDE_FRAC = 0.20                       # canonical quintile book (as S0)
CORR_GATE = 0.3                        # pairwise |corr| bound (pre-reg T-13)
IR2_GATE = 0.676                       # portfolio aggregate (0.822^2)
N_COMPONENTS_REQUIRED = 6

SIGNAL_ORDER = ["F1a_size", "F4a_flow", "F4b_oc", "F4c_vwapdev",
                "F5a_rateb", "F6a_monthend"]

# registered coverage blockers (T-20261208-13) -- не тестируются, документируются
COVERAGE_NOTES = {
    "F1b_div": "BLOCKED-for-data: dividends недоступны публично (у securities/{secid}.json "
               "блок dividends отсутствует; iss/cci/corp-actions/dividends отдаёт HTML-auth-стену).",
    "F2_basis": "infeasible-by-coverage: фьючерс на отдельные акции покрывает 4/494 имён "
                "(SBRF/GAZR/LKOH/AFLT) - кросс-секционный ранг нуждается в >=40 имён/день.",
    "F3_iv": "infeasible-by-coverage: опционы на отдельные акции покрывают 4/494 имён.",
    "F5b_banks": "infeasible: нет секторной классификации на диске (report-only).",
}

DEFAULT_ONE_MIN_ROOT = ("data/raw/moex_shares/RUN-20261207-224128-ca68936/candles")
DEFAULT_RGBITR = "data/raw/w1_basis/RUN-20261203-183500-w1bv/rgbitr.parquet"
DEFAULT_ISS_ROOT = "data/raw/iss_securities"


def _frame_sha(df: pd.DataFrame) -> str:
    arr = np.ascontiguousarray(df.to_numpy(dtype=float))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def resolve_issuesize(root: Path, run_id: str) -> tuple[dict[str, float], str]:
    """SECID->ISSUESIZE: reuse the newest cached parquet, else fetch from ISS.

    The single-request TQBR listing endpoint ignores ``start`` pagination, so
    it is fetched exactly once (like ``get_futures_securities``) and cached as
    ``data/raw/iss_securities/RUN-<run_id>/securities_size.parquet`` with a
    manifest.  Later runs reuse the cache -> byte-deterministic across runs.
    Returns ``(mapping, source)`` with ``source`` in ``{"cache", "fetch"}``.
    """
    root.mkdir(parents=True, exist_ok=True)
    cached = sorted(root.glob("RUN-*/securities_size.parquet"))
    if cached:
        df = pd.read_parquet(cached[-1])
        return _secid_size_map(df), "cache"
    client = MoexIssClient()
    path = "engines/stock/markets/shares/boards/TQBR/securities.json"
    cols = ["SECID", "ISSUESIZE"]
    params = {"iss.meta": "off", "iss.only": "securities",
              "securities.columns": ",".join(cols)}
    payload = client._get_resource(path, params)
    block = (payload or {}).get("securities") or {}
    rows = block.get("data") or []
    if not rows:
        raise RuntimeError("TQBR securities: empty block from ISS (fail-fast)")
    df = pd.DataFrame(rows, columns=block.get("columns") or cols)
    out = root / run_id          # run_id already has the RUN-<ts>-<sha7> prefix
    out.mkdir(parents=True, exist_ok=True)
    outpath = out / "securities_size.parquet"
    df.to_parquet(outpath, index=False)
    digest = hashlib.sha256(json.dumps(df.to_dict("records"),
                                       ensure_ascii=False, default=str).encode()).hexdigest()
    write_manifest(
        out, source="moex_iss", dataset="tqbr_securities_size",
        url=client._build_url(path, params), params={}, rows=len(df),
        min_ts=None, max_ts=None, sha256=digest,
        schema_version="1.0", git_sha=repo_git_sha())
    return _secid_size_map(df), "fetch"


def _secid_size_map(df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for _, row in df.iterrows():
        secid = str(row["SECID"])
        try:
            v = float(row["ISSUESIZE"])
        except (TypeError, ValueError):
            v = float("nan")
        if v == v and v > 0:
            out[secid] = v
    return out


def _build_signals(args: argparse.Namespace, cfg: XsecJudgeConfig,
                   frames: dict) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Build the 6 registered signals (+ base lowturn). Returns (signals, info)."""
    panel_df = load_panel(cfg.panel)
    close = frames["close"]
    open_w, high, low = wide(panel_df, "open"), frames["high"], frames["low"]
    waprice = wide(panel_df, "waprice")

    run_id = make_run_id()
    issuesize, issuesize_source = resolve_issuesize(Path(args.iss_root), run_id)
    from nn_robot.data.xsec_families import (
        flow_signal, month_end_signal, oc_signal, rate_beta_signal,
        size_signal, vwapdev_signal)

    rgb_close = pd.read_parquet(args.rgbitr)
    rgb_series = (rgb_close["CLOSE"].astype(float)
                  .set_axis(pd.to_datetime(rgb_close["TRADEDATE"])))
    rgb_series = rgb_series.sort_index()

    base = lowturn_signal(frames["value"], cfg.value_window, cfg.value_min_periods)
    signals = {
        "F1a_size": size_signal(issuesize, close),
        "F4a_flow": flow_signal(args.one_min_root, close),
        "F4b_oc": oc_signal(close, open_w, high, low),
        "F4c_vwapdev": vwapdev_signal(close, waprice),
        "F5a_rateb": rate_beta_signal(close, rgb_series),
        "F6a_monthend": month_end_signal(close),
        "lowturn": base,
    }
    info = {
        "issuesize_source": issuesize_source,
        "issuesize_n": int(len(issuesize)),
        "one_min_root": str(args.one_min_root),
        "rgbitr": str(args.rgbitr),
        "month_end_days": MONTH_END_DAYS,
        "rateb_window": RATEB_WINDOW, "rateb_min_periods": RATEB_MIN_PERIODS,
        "rateb_z_window": RATEB_Z_WINDOW, "rateb_z_min": RATEB_Z_MIN,
    }
    return signals, info


def _eval(cfg: XsecJudgeConfig, frames: dict,
          signals: dict[str, pd.DataFrame]) -> dict[str, dict]:
    out = {}
    for name, sig in signals.items():
        out[name] = evaluate_signal(
            sig, frames["r_next"], frames["el"], frames["active"],
            frames["seg"], frames["months"], frames["mkt"],
            cost=cfg.cost_one_way, hold=cfg.hold,
            min_names_for_stat=cfg.min_names_for_stat)
    return out


def _corr_matrix(cfg: XsecJudgeConfig, frames: dict, names: list[str],
                 signals: dict[str, pd.DataFrame]) -> tuple[dict, int, list]:
    el, active, seg = frames["el"], frames["active"], frames["seg"]
    r_next = frames["r_next"]
    m = ((seg == "train") & active).to_numpy(dtype=bool)
    grosses: dict[str, pd.Series] = {}
    for name in names:
        book = build_book(signals[name], el, active, hold=cfg.hold, side=SIDE_FRAC)
        grosses[name] = daily_gross(book, r_next)
    n_days = int(m.sum())
    g = np.vstack([grosses[n].to_numpy()[m] for n in names])
    mat = np.corrcoef(g)
    pairs: dict[str, float] = {}
    violations: list[str] = []
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            c = float(mat[i, j]) if n_days else float("nan")
            key = f"{a}<->{b}"
            pairs[key] = round(c, 4)
            if not np.isnan(c) and abs(c) > CORR_GATE:
                violations.append(key)
    return pairs, n_days, sorted(violations)


def _best_partial(names: list[str], results: dict, bits: dict,
                  corr_pairs: dict, netsh_val: dict) -> dict:
    """Largest orthogonally-consistent PASS subset, then max ΣIR² (val)."""
    passed = [n for n in names if bits[n][0]]
    best: dict = {"subset": [], "n": 0, "sum_ir2": 0.0}
    for k in range(len(passed), 0, -1):
        for sub in itertools.combinations(passed, k):
            ok = True
            for a, b in itertools.combinations(sub, 2):
                c = corr_pairs.get(f"{a}<->{b}", 0.0)
                if np.isnan(c) or abs(c) > CORR_GATE:
                    ok = False
                    break
            if not ok:
                continue
            ir2, _ = sum_ir2({n: netsh_val[n] for n in sub})
            if len(sub) > best["n"] or (len(sub) == best["n"] and ir2 > best["sum_ir2"]):
                best = {"subset": list(sub), "n": len(sub), "sum_ir2": ir2}
        if best["n"] > 0:
            break
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="S2b family-wide signals (PLAN-20261208e)")
    ap.add_argument("--config", default="configs/xsec_eval.yaml")
    ap.add_argument("--panel", default=None, help="override frozen panel path")
    ap.add_argument("--cost", type=float, default=None, help="override one-way cost")
    ap.add_argument("--one-min-root", default=DEFAULT_ONE_MIN_ROOT)
    ap.add_argument("--rgbitr", default=DEFAULT_RGBITR)
    ap.add_argument("--iss-root", default=DEFAULT_ISS_ROOT)
    ap.add_argument("--report", default=None, help="output JSON report")
    args = ap.parse_args()

    cfg = XsecJudgeConfig.from_yaml(args.config)
    if args.panel is not None:
        cfg.panel = args.panel
    if args.cost is not None:
        cfg.cost_one_way = args.cost

    frames = build_judge_frames(cfg.panel, cfg)
    signals, info = _build_signals(args, cfg, frames)
    results = _eval(cfg, frames, signals)

    names = SIGNAL_ORDER
    bits: dict[str, tuple[bool, dict]] = {}
    for name in names:
        bits[name] = signal_pass_bits(results[name])

    corr_names = names + ["lowturn"]
    corr_pairs, corr_days, corr_violations = _corr_matrix(
        cfg, frames, corr_names, signals)

    netsh_val = {name: results[name]["val"].get("net_sharpe_mo")
                 for name in names}
    sum_ir2_val, ir2_used = sum_ir2(netsh_val)
    n_pass = int(sum(1 for name in names if bits[name][0]))
    corr_ok = len(corr_violations) == 0
    ir2_ok = sum_ir2_val >= IR2_GATE
    verdict = ("PASS" if (n_pass >= N_COMPONENTS_REQUIRED and corr_ok and ir2_ok)
               else "FAIL")

    best_partial = _best_partial(names, results, bits, corr_pairs, netsh_val)

    run_id = make_run_id()
    signals_out: dict[str, dict] = {}
    for name in names:
        sig_blk = {"signal_sha256": _frame_sha(signals[name]),
                   "pass": bits[name][0], "pass_bits": bits[name][1],
                   "train": results[name]["train"], "val": results[name]["val"]}
        signals_out[name] = sig_blk

    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "trial": TRIAL,
        "panel": cfg.panel,
        "cost_one_way": cfg.cost_one_way,
        "train_end": cfg.train_end,
        "hold": cfg.hold,
        "n_test_days_read_but_never_used": int(frames["n_test_days"]),
        "coverage_notes": COVERAGE_NOTES,
        "config": info,
        "lowturn_reference": {"net_sharpe_mo_val": results["lowturn"]["val"]
                             .get("net_sharpe_mo"),
                              "train": {k: results["lowturn"]["train"][k]
                                        for k in ("rank_ic", "monotonicity",
                                                  "gross_bps_day",
                                                  "net_sharpe_mo")},
                              "val": {k: results["lowturn"]["val"][k]
                                      for k in ("rank_ic", "monotonicity",
                                                "gross_bps_day",
                                                "net_sharpe_mo")}},
        "done_when": {"rank_ic_ge": 0.02, "monotonicity_ge": 0.3,
                      "gross_bps_day_ge": 2.0, "net_sharpe_mo_ge": 0.25,
                      "no_flip": "NOT(up<=0 AND |up|>down)",
                      "year_sign_min_ic_days": 30,
                      "corr_gate": CORR_GATE, "ir2_gate": IR2_GATE,
                      "n_components_required": N_COMPONENTS_REQUIRED},
        "signals": signals_out,
        "corr": {"days_active_train": corr_days, "pairs": corr_pairs,
                 "violations": corr_violations, "gate_ok": corr_ok},
        "sum_ir2": {"value": sum_ir2_val, "components_used": ir2_used,
                    "gate_ok": ir2_ok},
        "n_pass_signals": n_pass,
        "best_partial": best_partial,
        "verdict": verdict,
    }
    # Results hash on the stable content. ``issuesize_source`` (fetch vs
    # cache) is run-context provenance, not a result: a first (fetch) and a
    # second (cache) run with the *same* ISSUESIZE rows are exactly the
    # determinism case we prove, so it stays in the payload (visible) but is
    # excluded from the content hash alongside run_id/git_sha/generated_utc.
    stable = {k: v for k, v in payload.items()
              if k not in ("run_id", "git_sha", "generated_utc",
                           "payload_sha256", "issuesize_source_excluded_from_hash")}
    if isinstance(stable.get("config"), dict):
        stable = dict(stable)
        stable["config"] = {k: v for k, v in stable["config"].items()
                            if k != "issuesize_source"}
    payload["issuesize_source_excluded_from_hash"] = True
    payload["payload_sha256"] = hashlib.sha256(
        json.dumps(stable, sort_keys=True, ensure_ascii=False,
                   separators=(",", ":")).encode("utf-8")).hexdigest()

    report = Path(args.report if args.report else f"reports/ic-first-S2-{run_id}.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    _write_md(report.with_suffix(".md"), payload)
    _print_table(payload)
    print(f"report -> {report}  (verdict={verdict}, "
          f"payload_sha256={payload['payload_sha256']})")


def _print_table(payload: dict) -> None:
    print(f"panel={payload['panel']}  cost_one_way={payload['cost_one_way']}  "
          f"hold={payload['hold']}  "
          f"test_read_never_used_days={payload['n_test_days_read_but_never_used']}")
    print(f"done_when: rankIC>=0.02 & mono>=0.3 & gross>=+2bps/d & netSh>=0.25 "
          f"& no_flip & year-sign (train AND val); |corr|<={payload['done_when']['corr_gate']}; "
          f"sumIR2>={payload['done_when']['ir2_gate']}")
    hdr = ("signal", "seg", "rankIC", "t", "mono", "gross bps/d", "turn/d",
           "net Sh", "down/up bps")
    print("%-12s %-5s %8s %6s %7s %12s %7s %8s %10s" % hdr)
    for name, blk in payload["signals"].items():
        for segment in ("train", "val"):
            st = blk[segment]
            print("%-12s %-5s %+8.4f %+6.2f %+7.3f %+12.2f %7.4f %+8.3f "
                  "%+6.1f/%+6.1f%s" % (
                      name, segment, st["rank_ic"], st["rank_ic_t"],
                      st["monotonicity"], st["gross_bps_day"],
                      st["turnover_day"], st["net_sharpe_mo"],
                      st["pnl_bps_down"], st["pnl_bps_up"],
                      "  <-PASS" if blk["pass"] and segment == "val" else ""))
    print(f"corr: days_active_train={payload['corr']['days_active_train']} "
          f"violations={payload['corr']['violations']} gate_ok={payload['corr']['gate_ok']}")
    print(f"sum_ir2={payload['sum_ir2']['value']} "
          f"(components {payload['sum_ir2']['components_used']}) "
          f"gate_ok={payload['sum_ir2']['gate_ok']}")
    print(f"n_pass_signals={payload['n_pass_signals']}"
          f"/{payload['done_when']['n_components_required']}")
    print(f"best_partial={json.dumps(payload['best_partial'])}")
    print("verdict:", payload["verdict"])


def _write_md(path: Path, payload: dict) -> None:
    lines = [f"# xsec-s2b {payload['run_id']}", "",
             f"- **verdict**: `{payload['verdict']}` (trial {payload['trial']})",
             f"- **panel**: `{payload['panel']}`",
             f"- **cost_one_way**={payload['cost_one_way']} **hold**={payload['hold']} "
             f"**train_end**={payload['train_end']}",
             f"- **git_sha** {payload['git_sha']} / generated {payload['generated_utc']}",
             f"- **payload_sha256**: `{payload['payload_sha256']}`",
             f"- **test read but never used days**: "
             f"{payload['n_test_days_read_but_never_used']}",
             f"- **config**: {payload['config']}",
             ""]
    lines.append("| signal | seg | rankIC | t | IC-days | mono | gross bps/d | "
                 "turn/d | net Sh | net %/mo | down/up bps | pass |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, blk in payload["signals"].items():
        for segment in ("train", "val"):
            st = blk[segment]
            lines.append("| %s | %s | %+.4f | %+.2f | %d | %+.3f | %+.2f | %.4f | "
                         "%+.3f | %+.3f | %+.1f/%+.1f | %s |" % (
                             name, segment, st["rank_ic"], st["rank_ic_t"],
                             st["rank_ic_days"], st["monotonicity"],
                             st["gross_bps_day"], st["turnover_day"],
                             st["net_sharpe_mo"], st["net_mean_pct_mo"],
                             st["pnl_bps_down"], st["pnl_bps_up"],
                             "PASS" if blk["pass"] else ""))
    lines.append("")
    lines.append("## corr (Pearson daily gross, common active train days)")
    lines.append("| pair | corr |")
    lines.append("|---|---|")
    for k, v in sorted(payload["corr"]["pairs"].items()):
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines += ["## done_when / вердикт",
              f"- **n_pass_signals**: {payload['n_pass_signals']} / "
              f"{payload['done_when']['n_components_required']}",
              f"- **corr_gate_ok**: {payload['corr']['gate_ok']} "
              f"(violations {payload['corr']['violations']})",
              f"- **sum_ir2**: {payload['sum_ir2']['value']} "
              f"(components {payload['sum_ir2']['components_used']}) "
              f"gate_ok={payload['sum_ir2']['gate_ok']}",
              f"- **best_partial**: n={payload['best_partial']['n']} "
              f"subset={payload['best_partial']['subset']} "
              f"sum_ir2={payload['best_partial']['sum_ir2']}",
              f"- **verdict**: `{payload['verdict']}`"]
    if payload["verdict"] == "FAIL":
        lines += ["", "## per-signal failed bits", "| signal | seg | failed bits | "
                  "year-fail | coverage-holes |", "|---|---|---|---|---|"]
        for name in payload["signals"]:
            blk = payload["signals"][name]
            for segment in ("train", "val"):
                b = blk["pass_bits"][segment]
                failed = [k for k in ("rank_ic_ge_0.02", "monotonicity_ge_0.3",
                                      "gross_bps_day_ge_2.0", "net_sharpe_mo_ge_0.25",
                                      "no_flip", "year_sign_ok") if not b[k]]
                lines.append(f"| {name} | {segment} | {failed} | {b['year_sign_fail_years']} | "
                             f"{b['n_ic_days_lt_30_years']} |")
    lines.append("")
    lines += ["## registered coverage blockers", ""]
    for k, v in payload["coverage_notes"].items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")
    lines.append("## lowturn reference (base)")
    lines.append(f"- val net_sharpe_mo: {payload['lowturn_reference']['net_sharpe_mo_val']}")
    lines.append(f"- train: {payload['lowturn_reference']['train']}")
    lines.append(f"- val: {payload['lowturn_reference']['val']}")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
