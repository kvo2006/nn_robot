"""A1 (VER-20261221-005-B4) — независимая арифметика отчёта B4.

Читает report JSON (путь — аргумент) и ПЕРЕСЧИТЫВАЕТ с нуля все производные
метрики по тем же формулам, что `bm_b4_20261222.py` (без импорта его функций):

  * payload_sha256 — та же схема: исключить generated_utc/elapsed_s/
    payload_sha256/canon_rerun/fit_secs/gpu; json.dumps(sort_keys=True,
    ensure_ascii=False, default=str);
  * nw_free == trades_per_month / K (K=5);
  * ev_net14 == ev_gross - 14.5;  ev_net10 == ev_gross - 10.0;
  * nwxev_net14 == nw*(ev-14.5)/100;
  * need_evg == GOAL/nw*100 + 14.5;  gap_ev == ev - need_evg;
  * delta_ev == ev - m0b_ev;  se_diff == sqrt(se^2 + m0b_se^2);
    ci = delta ± 1.96*se_diff;  pass_delta3 == (delta >= 3 and ci_lo > 0);
  * verdict: pass == any(pass_delta3 on ANCHOR_GEO for m1/m4).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

M0B_ANCHOR = {
    "H8/c16/SL2/TP2": (6.2, 6.71),
    "H8/c16/SL2/TP3": (3.4, 7.91),
    "H8/c16/SL2/TP4": (24.8, 8.64),
    "H16/c32/SL2/TP2": (-0.4, 8.38),
    "H16/c32/SL2/TP3": (22.8, 9.87),
    "H24/c48/SL2/TP2": (2.6, 8.97),
    "H24/c48/SL2/TP3": (22.5, 10.42),
    "H24/c48/SL2/TP4": (25.0, 11.67),
    "H8/c16/SL1/TP4": (-15.3, 6.23),
}
ANCHOR_GEO = "H24/c48/SL2/TP4"
COST_RT_BP, GOAL_PCT_MONTH, K = 14.5, 3.0, 5


def payload_sha(rep: dict) -> str:
    payload = {k: v for k, v in rep.items()
               if k not in ("generated_utc", "elapsed_s", "payload_sha256",
                            "canon_rerun", "fit_secs", "gpu")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False,
                   default=str).encode("utf-8")).hexdigest()


def check_row(model, geo, row, errors) -> None:
    geo_lab = f"{model}@{geo}"
    ev = row.get("ev_gross_bp")
    # --- производные от EV/себя ---
    # КАВЕАТ: отчёт хранит ev_gross_bp (1 dp) и nw_free (2 dp) уже округлёнными,
    # а need_evg/gap_ev/nwxev_net14 считает от НЕокруглённых локальных float.
    # Поэтому пересчёт от сохранённых (округлённых) значений даёт ≤0.1 bp шума.
    if ev is not None:
        if row["ev_net14_bp"] != round(ev - COST_RT_BP, 1):
            errors.append(f"{geo_lab}: ev_net14 != ev-14.5 "
                          f"({row['ev_net14_bp']} vs {round(ev-14.5,1)})")
        if row["ev_net10_bp"] != round(ev - 10.0, 1):
            errors.append(f"{geo_lab}: ev_net10 != ev-10 "
                          f"({row['ev_net10_bp']} vs {round(ev-10.0,1)})")
        if row["ev_net14_bp"] is not None and row.get("nw_free") is not None:
            got = row["nwxev_net14"]
            exp = round(row["nw_free"] * (ev - COST_RT_BP) / 100.0, 3)
            if abs(got - exp) > 0.006:
                errors.append(f"{geo_lab}: nwxev_net14 {got} != {exp} (±0.006)")
    # --- частота / геометрия ---
    tpm = row.get("trades_per_month")
    if tpm is not None and row.get("nw_free") is not None:
        if row["nw_free"] != round(tpm / K, 2):
            errors.append(f"{geo_lab}: nw_free != tpm/5 "
                          f"({row['nw_free']} vs {round(tpm/K,2)})")
    nw = row.get("nw_free")
    if nw:
        need = round(GOAL_PCT_MONTH / nw * 100.0 + COST_RT_BP, 1)
        if abs(row["need_evg_bp"] - need) > 0.15:
            errors.append(f"{geo_lab}: need_evg {row['need_evg_bp']} != {need} (±0.15)")
        if ev is not None and abs(row["gap_ev_bp"] - round(ev - need, 1)) > 0.15:
            errors.append(f"{geo_lab}: gap_ev {row['gap_ev_bp']} != {round(ev-need,1)} (±0.15)")
    # --- Δ/CI к M0b ---
    dv = row.get("delta_ev_bp")  # иногда в grid-строке нет delta; смотрим отдельно
    m0 = M0B_ANCHOR.get(geo)
    se = row.get("se_ev_bp")
    if m0 and ev is not None and se is not None:
        dlt = ev - m0[0]
        sd = (se ** 2 + m0[1] ** 2) ** 0.5
        ci_lo, ci_hi = dlt - 1.96 * sd, dlt + 1.96 * sd
        # если delta-блок присутствует в строке grid (не во всех версиях)
        if dv is not None:
            if dv != round(dlt, 1):
                errors.append(f"{geo_lab}: delta_ev {dv} != {round(dlt,1)}")
        # результаты CI сравниваются отдельно по delta-блокам
        return (geo_lab, round(dlt, 1), round(sd, 2),
                round(ci_lo, 1), round(ci_hi, 1),
                bool(dlt >= 3.0 and ci_lo > 0.0))
    return None


def main() -> int:
    path = Path(sys.argv[1])
    rep = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    print(f"=== A1 B4 arithmetic check: {path.name} ===")

    sha = payload_sha(rep)
    claimed = rep.get("payload_sha256")
    ok = claimed == sha
    print(f"payload_sha256 recompute: {sha[:16]}… vs claimed {claimed[:16] if claimed else None} -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        errors.append(f"payload_sha256 mismatch: {sha} vs {claimed}")

    delta_checks = []
    for model, rows in rep.get("grid", {}).items():
        for row in rows:
            d = check_row(model, row["geo"], row, errors)
            if d:
                delta_checks.append(d)
    # Сверка delta-блоков (если есть отдельная структура) — по grid-строкам:
    # в текущем формате delta лежит в rep['delta'][model]. Проверим и их.
    for model, dlist in rep.get("delta", {}).items():
        for dv in dlist:
            geo = dv["geo"]
            r = next((x for x in rep["grid"][model] if x["geo"] == geo), None)
            if r is None:
                errors.append(f"delta@{model}@{geo}: нет grid-строки")
                continue
            m0_ev, m0_se = M0B_ANCHOR.get(geo, (None, None))
            if dv["m0b_ev"] != m0_ev:
                errors.append(f"delta@{model}@{geo}: m0b_ev {dv['m0b_ev']} != {m0_ev}")
            se = r["se_ev_bp"]
            if se is not None:
                sd = (se ** 2 + m0_se ** 2) ** 0.5
                dlt = r["ev_gross_bp"] - m0_ev
                if dv["delta_ev_bp"] != round(dlt, 1):
                    errors.append(f"delta@{model}@{geo}: delta {dv['delta_ev_bp']} != {round(dlt,1)}")
                if dv["se_diff_bp"] != round(sd, 2):
                    errors.append(f"delta@{model}@{geo}: se_diff {dv['se_diff_bp']} != {round(sd,2)}")
                if dv["ci_lo"] != round(dlt - 1.96 * sd, 1) or \
                   dv["ci_hi"] != round(dlt + 1.96 * sd, 1):
                    errors.append(f"delta@{model}@{geo}: ci {dv['ci_lo']}/{dv['ci_hi']} != "
                                  f"{round(dlt-1.96*sd,1)}/{round(dlt+1.96*sd,1)}")
                exp_pass = bool(dlt >= 3.0 and (dlt - 1.96 * sd) > 0.0)
                if dv["pass_delta3"] != exp_pass:
                    errors.append(f"delta@{model}@{geo}: pass_delta3 {dv['pass_delta3']} != {exp_pass}")

    # --- инварианты строк ---
    for model, rows in rep.get("grid", {}).items():
        for row in rows:
            geo_lab = f"{model}@{row['geo']}"
            if row.get("n_test_in_aggregates") != 0:
                errors.append(f"{geo_lab}: n_test_in_aggregates != 0")
            if row.get("audit_lookahead") is not True:
                errors.append(f"{geo_lab}: audit_lookahead != True")
            if row.get("v2_eq_v3_none") is not True:
                errors.append(f"{geo_lab}: v2_eq_v3_none != True")

    inv = rep.get("invariants", {})
    print(f"invariants: n_obs {inv.get('n_obs')} max_day {inv.get('max_day')} "
          f"val_end {inv.get('val_end')} n_test {inv.get('n_test')} val_day_share {inv.get('val_day_share')}")
    if inv.get("n_test") != 0:
        errors.append(f"invariants.n_test != 0")
    if inv.get("max_day") != inv.get("val_end"):
        errors.append(f"max_day {inv.get('max_day')} != val_end {inv.get('val_end')}")

    # --- placebo ---
    for m, p in rep.get("placebo", {}).items():
        pv = p.get("p_value")
        print(f"placebo[{m}]: p={pv} n_perms={p.get('n_perms')} real_ev={p.get('real_ev_bp')}")
        if not (isinstance(pv, (int, float)) and 0.0 <= pv <= 1.0):
            errors.append(f"placebo[{m}]: p_value вне [0,1]")

    # --- verdict ---
    vd = rep.get("verdict", {})
    primary = vd.get("primary_delta", {})
    exp_pass = any(dv >= 3.0 for dv in primary.values())
    if vd.get("pass") != exp_pass:
        errors.append(f"verdict.pass {vd.get('pass')} != {exp_pass} (primary_delta {primary})")
    if vd.get("m0b_anchor_ev") != M0B_ANCHOR[ANCHOR_GEO][0]:
        errors.append(f"verdict m0b_anchor_ev != 25.0")
    print(f"verdict: pass={vd.get('pass')} primary_delta={primary} rationale={vd.get('rationale')}")

    if errors:
        print(f"\n=== FAIL: {len(errors)} errors ===")
        for e in errors:
            print(" -", e)
        return 1
    print("\n=== OK: all arithmetic/invariant checks PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
