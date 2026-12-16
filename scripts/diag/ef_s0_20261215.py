"""E0 canonical judge report (EVENT-FOUNDRY, ADR-0034) — anchors power oracle curve.

Canonicalizes the 2026-12-15 probes (§0 of STATE/PLAN) into a single frozen
judge report on the **frozen** sf_ds1 store (bounds NOT moved).  The judge
module ``nn_robot.signal.ef_metrics`` is what every later wave (E1–E6) runs
scores/models through; this script proves it + locks the numbers:

  * **anchor 1-в-1** vs S6: X5 train 3.035 / −2.574 / −16.007, V0 4.064 /
    −4.408, trainval X5 1.913 / −6.484 (month = ``d_ex.to_period('M')``,
    caps 8/5, RISK 0.004, event cost).  Byte-exact reproduction.
  * **power** (null, B=600 seed 20261213 + control B=300 seed 20261215):
    Δ-book SD → MDE₈₀ = 0.720 %/мес (control 0.718), partial rank-IC SD →
    MDE₈₀ = 0.099 (control 0.110); MDE-factor 2.485.
  * **SK-gate power**: ≈50/90/99 % at IC 0.10/0.15/0.20 (SE 0.040).
  * **oracle + caps**: oracle book 7.694 train / 7.087 trainval (gap
    +4.66/+5.17), caps bind 49.3 % M1a / 34.3 % M1b.
  * **skill→money curve** (60 reps, seed 20261215) + exact-residual rows.
  * **baseline & positive control of the judge**: blind ``zfam(dyield)``
    (SK point = 0, BK Δ = 0 by construction) and a known-skill synthetic
    predictor (SK high, BK > 0) — proves the gate measures skill, not bias.

Determinism: fixed RandomState seeds and draw order → canon == RERUN
(byte-identical reports, same ``payload_sha256``; only ``generated_utc`` is
excluded from the hash).  CPU-only (RULES §6: judge is a short CPU calc).

Pre-reg: T-20261215-43.  Output: ``reports/ef-s0-20261215.{json,md}``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.signal import ef_metrics as m  # noqa: E402

DS = ROOT / "data/processed/sf_ds1/RUN-20261214-164954-sfds1/sf_ds1.parquet"
OUT_J = ROOT / "reports" / "ef-s0-20261215.json"
OUT_MD = ROOT / "reports" / "ef-s0-20261215.md"

# S6 frozen anchors (report sf-s6-20261214.json, X5 selected cell)
ANCHOR = {
    "X5_train_mean": 3.035, "X5_train_p5": -2.574, "X5_train_worst": -16.007,
    "V0_train_mean": 4.064, "V0_train_p5": -4.408,
    "X5_trainval_mean": 1.913, "X5_trainval_p5": -6.484,
}
ANCHOR_TOL = 0.001


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def _skill_score(d, lam=0.7, seed=20261215):
    """Known-skill positive control: residual rank(net_R|dyield) on a fixed
    noise-free basis (deterministic), so the SK/BK gates must light up."""
    tr = d[d["seg"] == "train"].reset_index(drop=True)
    x = tr.copy()
    x["rz"] = x.groupby(["family", "month"])["dyield"].rank(pct=True)
    x["ry"] = x.groupby(["family", "month"])["net_R"].rank(pct=True)
    r = np.full(len(x), np.nan)
    for _, g in x.groupby(["family", "month"]):
        zz = g["rz"].to_numpy(float)
        yy = g["ry"].to_numpy(float)
        Z = np.column_stack([np.ones(len(zz)), zz])
        r[g.index.to_numpy()] = yy - Z @ np.linalg.lstsq(Z, yy, rcond=None)[0]
    score = m.zfam(tr, "dyield").to_numpy(float) + lam * r
    return tr, score


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E0 canon judge (T-20261215-43)")
    ap.add_argument("--smoke", action="store_true",
                    help="reduced B (plumbing only) -> .tmp/, not reports/")
    args = ap.parse_args(argv)

    smoke = args.smoke
    smoke_b = 40
    smoke_reps = 4

    d = m.load_events(DS)
    tr = d[d["seg"] == "train"].reset_index(drop=True)
    tv = d.reset_index(drop=True)

    # ---- anchor parity ------------------------------------------------------
    zy_tr = m.zfam(tr, "dyield")
    zy_tv = m.zfam(tv, "dyield")
    x5_tr = m.book(tr, zy_tr, caps=m.CAPS)
    v0_tr = m.book(tr, zy_tr, caps=m.CAPS_V0)
    x5_tv = m.book(tv, zy_tv, caps=m.CAPS)
    anchors = {
        "X5_train": {"mean": round(float(x5_tr.mean()), 3),
                     "p5": round(float(x5_tr.quantile(0.05)), 3),
                     "worst": round(float(x5_tr.min()), 3)},
        "V0_train": {"mean": round(float(v0_tr.mean()), 3),
                     "p5": round(float(v0_tr.quantile(0.05)), 3)},
        "X5_trainval": {"mean": round(float(x5_tv.mean()), 3),
                        "p5": round(float(x5_tv.quantile(0.05)), 3)},
    }
    anchor_checks = {
        "x5_train_mean_ok": abs(anchors["X5_train"]["mean"] - ANCHOR["X5_train_mean"]) <= ANCHOR_TOL,
        "x5_train_p5_ok": abs(anchors["X5_train"]["p5"] - ANCHOR["X5_train_p5"]) <= ANCHOR_TOL,
        "x5_train_worst_ok": abs(anchors["X5_train"]["worst"] - ANCHOR["X5_train_worst"]) <= ANCHOR_TOL,
        "v0_train_mean_ok": abs(anchors["V0_train"]["mean"] - ANCHOR["V0_train_mean"]) <= ANCHOR_TOL,
        "v0_train_p5_ok": abs(anchors["V0_train"]["p5"] - ANCHOR["V0_train_p5"]) <= ANCHOR_TOL,
        "x5_trainval_mean_ok": abs(anchors["X5_trainval"]["mean"] - ANCHOR["X5_trainval_mean"]) <= ANCHOR_TOL,
        "x5_trainval_p5_ok": abs(anchors["X5_trainval"]["p5"] - ANCHOR["X5_trainval_p5"]) <= ANCHOR_TOL,
    }

    # ---- power tables -------------------------------------------------------
    power = (m.power_tables(tr, b=smoke_b, ctrl_b=max(smoke_b // 2, 20))
             if smoke else m.power_tables(tr))
    mde_factor = round(m.MDE80_Z, 3)
    if not smoke:
        power["mde_factor"] = mde_factor

    # ---- SK/BK gate diagnostics ----------------------------------------------
    if smoke:
        sk_blind = m.sk_stats(tr, zy_tr, boot_b=smoke_b, placebo_b=smoke_b // 2)
        bk_blind = m.bk_stats(tr, zy_tr, boot_b=smoke_b)
    else:
        sk_blind = m.sk_stats(tr, zy_tr)
        bk_blind = m.bk_stats(tr, zy_tr)

    tr2, s_pos = _skill_score(d)
    if smoke:
        sk_pos = m.sk_stats(tr2, s_pos, boot_b=smoke_b, placebo_b=smoke_b // 2)
        bk_pos = m.bk_stats(tr2, s_pos, boot_b=smoke_b)
        oracle = m.oracle_and_caps(d)
        curve = m.skill_money_curve(d, reps=smoke_reps)
    else:
        sk_pos = m.sk_stats(tr2, s_pos)
        bk_pos = m.bk_stats(tr2, s_pos)
        oracle = m.oracle_and_caps(d)
        curve = m.skill_money_curve(d)
    sk_gate_pow = m.sk_gate_power(0.04)

    results = {
        "dataset": {"path": str(DS), "n_train": int(len(tr)),
                    "n_trainval": int(len(tv)),
                    "events_train_family": tr["family"].value_counts().to_dict()},
        "anchors": anchors,
        "anchor_checks": anchor_checks,
        "anchor_all_ok": bool(all(anchor_checks.values())),
        "power": power,
        "sk_gate_power_se004": sk_gate_pow,
        "sk_blind": sk_blind,
        "bk_blind": bk_blind,
        "sk_positive_control": sk_pos,
        "bk_positive_control": bk_pos,
        "oracle_and_caps": oracle,
        "skill_money_curve": curve,
    }

    out = {
        "wave": "E0",
        "pre_reg": "T-20261215-43",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "caps": {k: v for k, v in m.CAPS.items()},
            "caps_v0": {k: v for k, v in m.CAPS_V0.items()},
            "risk": m.RISK, "yield_band": list(m.YIELD_BAND),
            "min_cell_n": m.MIN_CELL_N,
            "month_semantics": "d_ex.to_period('M')",
            "cost": "event cost_R (futures 2.1 bp round-trip)",
            "boot_b": m.BOOT_B, "boot_seed": m.BOOT_SEED,
            "placebo_b": m.PLACEBO_B, "placebo_seed": m.PLACEBO_SEED,
            "power_b": m.POWER_B, "power_seed": m.POWER_SEED,
            "power_ctrl_b": m.POWER_CTRL_B, "power_ctrl_seed": m.POWER_CTRL_SEED,
            "skill_reps": m.SKILL_REPS, "skill_seed": m.SKILL_SEED,
            "smoke": smoke,
        },
        "results": results,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("ef-s0-20261215-smoke.json" if smoke else "ef-s0-20261215.json")
    out_md = out_dir / ("ef-s0-20261215-smoke.md" if smoke else "ef-s0-20261215.md")
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "anchor_all_ok": out["results"]["anchor_all_ok"],
        "anchors": anchors,
        "power_primary": power["primary"] if not smoke else {"smoke": True},
        "power_control": power["control"] if not smoke else {"smoke": True},
        "sk_blind_point": sk_blind["point"],
        "bk_blind_delta": bk_blind["delta"],
        "sk_pos_point": sk_pos["point"], "bk_pos_delta": bk_pos["delta"],
        "payload_sha256": out["payload_sha256"],
        "smoke": smoke,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def render_md(out: dict) -> str:
    r = out["results"]
    L = ["# E0 — канон-судья EVENT-FOUNDRY (ADR-0034), pre-reg T-20261215-43\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    L.append(f"- данные: frozen sf_ds1 (границы не двигались), train "
             f"{r['dataset']['n_train']} (M1a {r['dataset']['events_train_family']}), "
             f"trainval {r['dataset']['n_trainval']}; caps {out['params']['caps']}, "
             f"risk {out['params']['risk']}, месяц `d_ex.to_period('M')`")

    a = r["anchors"]
    L.append(f"\n## Якорь S6 X5 1-в-1\n"
             f"- X5 train mean **{a['X5_train']['mean']}** (S6 3.035), p5 "
             f"**{a['X5_train']['p5']}** (−2.574), worst **{a['X5_train']['worst']}** "
             f"(−16.007); V0 train **{a['V0_train']['mean']}**/{a['V0_train']['p5']} "
             f"(4.064/−4.408); trainval X5 **{a['X5_trainval']['mean']}**/"
             f"{a['X5_trainval']['p5']} (1.913/−6.484) → anchor_all_ok "
             f"**{r['anchor_all_ok']}**")

    p = r["power"]
    L.append(f"\n## Мощность (null, perm dyield в (family,month))\n")
    if "primary" in p:
        pp, pc = p["primary"], p["control"]
        L.append(f"- первичный (B={pp['B']} seed {pp['seed']}): Δ-book SD "
                 f"{pp['book_sd']} → **MDE₈₀ {pp['book_mde80']}** %/мес (q99 "
                 f"{pp['book_q99_abs']}); partial IC SD {pp['ic_sd']} → "
                 f"**MDE₈₀ {pp['ic_mde80']}** (q99 {pp['ic_q99_abs']}; "
                 f"probe_recheck4 global-rank q99 {pp['ic_q99_recheck4_global_abs']} — "
                 f"SD/MDE совпадают, хвост больше из-за глобального ранжирования)")
        L.append(f"- контроль (B={pc['B']} seed {pc['seed']}): Δ-book "
                 f"{pc['book_sd']} → {pc['book_mde80']}; partial IC {pc['ic_sd']} "
                 f"→ {pc['ic_mde80']}; MDE-фактор {p.get('mde_factor')}")
    else:
        L.append("- smoke: истинные значения не считались (B сокращён)")
    g = r["sk_gate_power_se004"]
    L.append(f"- SK-гейт (point≥0.10∧CI LB>0, SE 0.040): мощность "
             f"{g['0.1']}/{g['0.15']}/{g['0.2']} при IC 0.10/0.15/0.20")

    skb, bkb = r["sk_blind"], r["bk_blind"]
    L.append(f"\n## Базис: слепое правило `zfam(dyield)`\n"
             f"- SK point {skb['point']} (CI {skb['ci95']}, LB>0 "
             f"{skb['ci_lb_gt_0']}); placebo real {skb['placebo']['real']} ≥ q99 "
             f"{skb['placebo']['q99']} ({skb['placebo']['pass_q99']}); клеток "
             f"{skb['n_cells']}/мес {skb['n_months']}")
    L.append(f"- BK Δ **{bkb['delta']}** (CI {bkb['ci95']}, LB>0 "
             f"{bkb['ci_lb_gt_0']}); blind {bkb['blind_mean']}, model "
             f"{bkb['model_mean']}, p5 {bkb['model_p5']}, мес {bkb['n_months']}")

    skp, bkp = r["sk_positive_control"], r["bk_positive_control"]
    L.append(f"\n## Позитивный контроль (skilled predictor)\n"
             f"- SK point {skp['point']} (CI {skp['ci95']}, LB>0 "
             f"{skp['ci_lb_gt_0']}); BK Δ {bkp['delta']} (CI {bkp['ci95']}) — "
             f"судья должен видеть навык (SK≫0, BK>0)")

    oc = r["oracle_and_caps"]
    L.append(f"\n## Оракул и кап-связывание\n")
    for sc_key in ("train", "trainval"):
        o = oc[sc_key]
        L.append(f"- {sc_key}: blind {o['blind_mean']} (p5 {o['blind_p5']}), V0 "
                 f"{o['v0_mean']} (p5 {o['v0_p5']}), **oracle {o['oracle_mean']}** "
                 f"(gap {o['oracle_gap']}), зазор до цели 2.914: {o['gap_to_goal_pct_month']}")
    for fam, cb in oc["cap_binding"].items():
        L.append(f"- кап {fam}: событий/мес {cb['mean_events_per_month']}, "
                 f"мес<кап {cb['share_months_lt_cap']}, выбрано {cb['mean_selected']} "
                 f"({cb['selected_share']:.1%})")

    sc = r["skill_money_curve"]
    L.append(f"\n## Кривая навык→деньги ({sc['reps']} повторов, seed "
             f"{sc['seed']})\n")
    L.append(f"- базовый якорь (blind): train {sc['base_anchor']['train']}, "
             f"trainval {sc['base_anchor']['trainval']};  шум c="
             f"{sc['noise_c']}")
    L.append("| skill_target | lam | pred_ic | ic_train | ic_trainval | Δtrain ±SE | Δtrainval ±SE |")
    L.append("|---|---|---|---|---|---|---|")
    for row in sc["rows"]:
        L.append(f"| {row['skill_target']} | {row['lam']} | {row['pred_ic']} | "
                 f"{row['ic_train']} | {row['ic_trainval']} | {row['dtrain']} ±{row['dtrain_se']} | "
                 f"{row['dtrainval']} ±{row['dtrainval_se']} |")
    L.append(f"- точный остаток (λ=0.70/1.50): train {sc['exact_residual']['0.70']['train']}/"
             f"{sc['exact_residual']['1.50']['train']}, trainval "
             f"{sc['exact_residual']['0.70']['trainval']}/{sc['exact_residual']['1.50']['trainval']}")

    L.append("\n## Итог\n"
             f"- anchor_all_ok **{r['anchor_all_ok']}**; книги/мощность/оракул/"
             f"кривая канонизированы (пробники §0 → reports/ef-s0-20261215). "
             f"`test` не читался/не сжигался; frozen read-only; цель/риск/"
             f"сплит/геометрия не менялись; живая торговля запрещена (G7/G8).")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
