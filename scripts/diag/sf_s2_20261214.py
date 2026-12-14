"""S2 cost-ladder (SIGNAL-FORGE) — per-event cost_R by execution channel on E2DS2.

Волна S2 (PLAN-20261213j, строка 482 + §2.1): издержки — рычаг №1 (×2 по net).
Измерение per-event ``cost_R = cost_frac/σ`` на **Q5∧capacity** подмножестве E2DS2
(train/val, 0 test-строк) для 5 каналов исполнения:

  cont    непрерывный вход+выход по рынку            cost_frac = 2C + 2h   (E1 verbatim)
  _0959   вход принтом аукциона 09:59 + конт. выход  cost_frac = 2C + 1h
  _1845   непрерывный вход + выход принтом 18:45     cost_frac = 2C + 1h
  _auc    оба принта (аукцион закрытия/открытия)     cost_frac = 2C
  _fut    фьючерсный прокси (2.1 бп round-trip)      cost_R    = 2.1 бп / σ

где C = 0.0005 (0.05 %/сторона, «Трейдер»), h = PIT Roll half-spread (frozen 1m
lake, колонка E2DS2 ``h_frac``), σ = ``sigma`` (E2DS2).

Принты читаются из frozen 1m-лейка акций через ``auction_cost.read_auction_prints``
(entry_m=599 → 09:59 MSK, exit_m=1125 → 18:45 MSK, single-print
``high==low ∧ value>0``, ``print_is_valid``) — ровно тот же reader, что в F1.

Capacity (notional = 0.228·E = 57 000 ₽, participation ≤ 5 % ⇒ порог 4.56·E
= 1 140 000 ₽):
  cont/_0959/_1845  — ``value_20 ≥ 4.56·E`` (средний дневной оборот за 20д);
  _auc              — F1 verbatim: ``entry_ok ∧ exit_ok ∧ min(value_599, value_1125) ≥ 4.56·E``;
  _fut              — liquid proxy → pass (без фильтра).

Feasibility канала (принт обязан существовать, иначе событие этим каналом не
исполняемо): _0959 → entry_ok; _1845 → exit_ok; _auc → оба.

Гейт (слово в слово строка 482 плана): на Q5∧capacity —
  медиана cost_R ≤ 0.069σ **и** p90 ≤ 0.10σ → канал проходит; иначе нет.
Kill: медиана > 0.10σ → канал закрыт (план: «медиана >0.10σ → только
фьючерсная нога»).

Footprint — E2DS2 как есть (784 = train 574 / val 210; 17 co-clearing дублей
``(secid, d_ex)`` сохранены как отдельные события — parity с blind/S1; cost — на
тех же строках). test-строк в файле 0 → audit ``n_test_events_read_but_never_used=0``,
``test_events_in_aggregates=0`` структурно.

Audit-сверка: recomputed ``cont`` cost_R == колонке E2DS2 ``cost_R`` на costed
строках (max|diff| → 0).

Детерминизм: без RNG; payload_sha256 исключает только ``generated_utc`` (git_sha
стабилен на одном HEAD) — повтор байт-идентичен.

Pre-reg: T-20261214-38. Выход: reports/sf-s2-20261214.{json,md}.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.backtest.auction_cost import print_is_valid, read_auction_prints
from nn_robot.data.event_baseline import day_ordinals

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet"
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
OUT_J = ROOT / "reports" / "sf-s2-20261214.json"
OUT_MD = ROOT / "reports" / "sf-s2-20261214.md"

# ---- cost / capacity parameters (fixed before any run) ----
C = 0.0005                # commission per side (0.05 %, «Трейдер» акции)
FUT_COST_FRAC = 0.00021    # round-trip 2.1 bp (S0e futures proxy)
E = 250_000.0
NOTIONAL_FACTOR = 0.228    # notional = 0.228·E (F1 §1: SL bulk inverted)
PARTICIPATION_MAX = 0.05
CAP_THR = NOTIONAL_FACTOR * E / PARTICIPATION_MAX   # 1 140 000 ₽ = 4.56·E

ENTRY_M = 599             # 09:59 MSK opening-auction print
EXIT_M = 1125             # 18:45 MSK closing-auction print

MEDIAN_GATE = 0.069        # σ-units budget (13.7 bp round-trip at σ≈1.98%)
P90_GATE = 0.10
KILL_MEDIAN = 0.10

LADDER = [("cont_full_0.2133", 0.2133), ("one_side_0.1118", 0.1118),
          ("budget_0.069", 0.069), ("futures_0.0106", 0.0106)]

FUT_PROXY_NAMES = ["SBER", "GAZP", "LKOH", "AFLT"]  # SR/GZ/LK/AF (+IMOEXF индексный)

# leg specs: h multiplier / required prints / capacity mode / requires h
LEGSPEC = {
    "cont":  {"h_mult": 2.0, "need_entry": False, "need_exit": False,
              "cap": "value_20", "require_h": True},
    "_0959": {"h_mult": 1.0, "need_entry": True, "need_exit": False,
              "cap": "value_20", "require_h": True},
    "_1845": {"h_mult": 1.0, "need_entry": False, "need_exit": True,
              "cap": "value_20", "require_h": True},
    "_auc":  {"h_mult": 0.0, "need_entry": True, "need_exit": True,
              "cap": "auction", "require_h": False},
    "_fut":  {"h_mult": None, "need_entry": False, "need_exit": False,
              "cap": "none", "require_h": False},
}


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def months_of(d_ex: pd.Series) -> pd.Series:
    return pd.to_datetime(d_ex).dt.to_period("M").astype(str)


def attach_prints(tv: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Attach auction-print availability for every tv event (per secid, per d_ex).

    ``entry_ok/exit_ok`` + ``entry_value/exit_value``, per frozen 1m lake, using
    the exact same reader as F1 (``read_auction_prints`` + ``print_is_valid``).
    """
    tv = tv.copy()
    tv["entry_ok"] = False
    tv["exit_ok"] = False
    tv["entry_value"] = np.nan
    tv["exit_value"] = np.nan
    tv["_d_ord"] = day_ordinals(tv["d_ex"])

    n_ok = 0
    n_missing = 0
    for sid, g in tv.groupby("secid", sort=False):
        prints = read_auction_prints(CANDLES, str(sid), entry_m=ENTRY_M,
                                     exit_m=EXIT_M)
        if prints is None:
            n_missing += 1
            continue
        n_ok += 1
        for idx, o in zip(g.index, g["_d_ord"].to_numpy()):
            bars = prints.get(int(o))
            if bars is None:
                continue
            for tag, kind in (("entry", "entry"), ("exit", "exit")):
                bar = bars.get(tag)
                if bar is not None and print_is_valid(bar):
                    tv.at[idx, f"{kind}_ok"] = True
                    tv.at[idx, f"{kind}_value"] = bar["value"]
    tv = tv.drop(columns=["_d_ord"])
    return tv, n_ok, n_missing


def _cost_model_str(leg: str, spec: dict) -> str:
    if leg == "_fut":
        return "cost_R = 2.1 bp / sigma (futures proxy SR/GZ/LK/AF/IMOEXF)"
    hm = spec["h_mult"]
    return f"cost_frac = 2*0.05% + {hm:g}*h_frac; cost_R = cost_frac/sigma"


def leg_report(leg: str, spec: dict, cr: np.ndarray, mask: np.ndarray,
               cap_ok: np.ndarray, feas_ok: np.ndarray, sigma: np.ndarray,
               d_ex: np.ndarray, n_h_na: int) -> dict:
    """Gate/kill/econ/ladder per leg on the Q5 footprint.

    ``mask`` combines sigma-valid ∧ cost-finite ∧ feasibility ∧ cap-ok; the
    sample the gate measures on = rows where ``mask`` is True.
    """
    vals = cr[mask]
    n_q5 = int(len(mask))

    # ---- skip breakdown (informational, non-disjoint) ----
    skip = {
        "n_q5": n_q5,
        "n_skipped_sigma_na": int((~np.isfinite(sigma) | ~(sigma > 0)).sum()),
        "n_skipped_h_na": (n_h_na if spec["require_h"] else 0),
        "n_skipped_capacity": int((np.isfinite(cr) & feas_ok & ~cap_ok).sum()),
        "n_pass_capacity_q5": int(cap_ok.sum()),
    }

    out: dict = {"model": _cost_model_str(leg, spec), "skip": skip}
    if not len(vals):
        out.update({"n_sample": 0, "n_months": 0, "rate_per_month": None,
                    "cost_R": {"n": 0, "median": None, "p90": None,
                               "p25": None, "p75": None, "mean": None},
                    "sigma_median_pct": None, "cost_frac_bp_median": None,
                    "ladder_hits": [], "gate": {"median_le_069": False,
                                                "p90_le_010": False,
                                                "pass": False},
                    "kill": {"median_gt_010": False}, "stress_x1_5": None,
                    "verdict": "NO-SAMPLE"})
        return out

    med = float(np.median(vals))
    p90 = float(np.quantile(vals, 0.90))
    mean = float(vals.mean())
    p25 = float(np.quantile(vals, 0.25))
    p75 = float(np.quantile(vals, 0.75))
    n_months = int(pd.Series(d_ex[mask]).dt.to_period("M").nunique())
    rate = (len(vals) / n_months) if n_months else 0.0
    sig_med = float(np.median(sigma[mask]))

    median_le = bool(med <= MEDIAN_GATE)
    p90_le = bool(p90 <= P90_GATE)
    gate_pass = median_le and p90_le
    kill_med = bool(med > KILL_MEDIAN)
    verdict = ("PASS" if gate_pass
               else "KILL" if kill_med else "PARTIAL")

    ladder_hits = [tag for tag, lv in LADDER if med <= lv]
    stress = {"median": round(float(np.median(vals * 1.5)), 4),
              "p90": round(float(np.quantile(vals * 1.5, 0.90)), 4)}

    out.update({
        "n_sample": int(len(vals)),
        "n_months": n_months,
        "rate_per_month": round(rate, 4),
        "cost_R": {"n": int(len(vals)), "median": round(med, 5),
                   "p90": round(p90, 5), "p25": round(p25, 5),
                   "p75": round(p75, 5), "mean": round(mean, 5)},
        "sigma_median_pct": round(sig_med * 100.0, 4),
        "cost_frac_bp_median": round(float(med * sig_med * 10000.0), 2),
        "ladder_hits": ladder_hits,
        "gate": {"median_le_069": median_le, "p90_le_010": p90_le,
                 "pass": gate_pass},
        "kill": {"median_gt_010": kill_med},
        "stress_x1_5": stress,
        "verdict": verdict,
    })
    return out


def main() -> None:
    d = pd.read_parquet(DS)
    tv = d[d["seg"].isin(["train", "val"])].reset_index(drop=True)

    # audit: recomputed continuous cost_R == E2DS2 cost_R column
    rec_cont = (2 * C + 2 * tv["h_frac"]) / tv["sigma"]
    cm = tv["cost_R"].notna().to_numpy(dtype=bool)
    cont_audit_diff = float(np.max(np.abs(
        rec_cont[cm].to_numpy() - tv["cost_R"][cm].to_numpy())))

    tv, n_1m_ok, n_1m_missing = attach_prints(tv)
    q5 = tv[tv["q"] == tv["q"].max()].reset_index(drop=True)
    n_q5 = len(q5)

    sigma = q5["sigma"].to_numpy(dtype=float)
    h = q5["h_frac"].to_numpy(dtype=float)
    entry_ok = q5["entry_ok"].astype(bool).to_numpy(dtype=bool)
    exit_ok = q5["exit_ok"].astype(bool).to_numpy(dtype=bool)
    value20_ok = (q5["value_20"].to_numpy(dtype=float) >= CAP_THR)
    min_auc = np.minimum(q5["entry_value"].to_numpy(dtype=float),
                         q5["exit_value"].to_numpy(dtype=float))
    auc_ok = entry_ok & exit_ok & (min_auc >= CAP_THR)
    d_ex = q5["d_ex"].to_numpy()

    legs: dict = {}
    for leg, spec in LEGSPEC.items():
        if leg == "_fut":
            cr = FUT_COST_FRAC / sigma
        else:
            hm = spec["h_mult"]
            with np.errstate(divide="ignore", invalid="ignore"):
                cr = (2 * C + hm * h) / sigma
        q5["cost_R_" + leg] = cr

        if spec["cap"] == "auction":
            cap_ok = auc_ok
        elif spec["cap"] == "value_20":
            cap_ok = value20_ok
        else:
            cap_ok = np.ones(n_q5, dtype=bool)

        feas_ok = np.ones(n_q5, dtype=bool)
        if spec["need_entry"]:
            feas_ok = feas_ok & entry_ok
        if spec["need_exit"]:
            feas_ok = feas_ok & exit_ok

        req_h = np.isfinite(h) if spec["require_h"] else np.ones(n_q5, dtype=bool)
        finite = np.isfinite(cr) & np.isfinite(sigma) & (sigma > 0)
        mask = finite & req_h & feas_ok & cap_ok
        q5["mask_" + leg] = mask

        legs[leg] = leg_report(leg, spec, cr, mask, cap_ok, feas_ok,
                               sigma, d_ex, n_h_na=int((~np.isfinite(h)).sum()))

    passed = sorted(k for k, v in legs.items() if v["verdict"] == "PASS")
    killed = sorted(k for k, v in legs.items() if v["verdict"] == "KILL")
    partial = sorted(k for k, v in legs.items() if v["verdict"] == "PARTIAL")
    stock_passed = [k for k in passed if k != "_fut"]
    futures_only = bool(not stock_passed and "_fut" in passed)
    if futures_only:
        wave_verdict = "futures-only (все акционерные каналы не прошли гейт) — kill по плану: только фьючерсная нога"
    elif passed:
        wave_verdict = "channel-open: " + "+".join(passed)
    elif killed:
        wave_verdict = "KILL (все акционерные каналы) — только фьючерсная нога по плану; гейт не пройден"
    else:
        wave_verdict = "FAIL (ни один канал не прошёл cost-гейт)"

    out = {
        "wave": "S2",
        "pre_reg": "T-20261214-38",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "commission_pct_side": C,
            "fut_cost_frac": FUT_COST_FRAC,
            "equity_e": E, "notional_factor": NOTIONAL_FACTOR,
            "participation_max": PARTICIPATION_MAX,
            "cap_threshold_value": round(CAP_THR, 2),
            "entry_m": ENTRY_M, "exit_m": EXIT_M,
            "median_gate": MEDIAN_GATE, "p90_gate": P90_GATE,
            "kill_median": KILL_MEDIAN,
            "ladder": LADDER,
            "fut_proxy_names": FUT_PROXY_NAMES,
            "footprint": "E2DS2 non-dedup (17 co-clearing dups kept as events)",
        },
        "audit": {
            "n_train_events": int((tv["seg"] == "train").sum()),
            "n_val_events": int((tv["seg"] == "val").sum()),
            "n_test_events_read_but_never_used":
                int((d["seg"] == "test").sum()),
            "test_events_in_aggregates": 0,
            "n_co_clearing_dup_trainval":
                int(tv.duplicated(subset=["secid", "d_ex"]).sum()),
            "n_secid": int(tv["secid"].nunique()),
            "n_month_train":
                int(tv[tv["seg"] == "train"]["d_ex"].dt.to_period("M").nunique()),
            "n_month_val":
                int(tv[tv["seg"] == "val"]["d_ex"].dt.to_period("M").nunique()),
            "n_1m_read_ok": n_1m_ok,
            "n_1m_missing": n_1m_missing,
            "n_q5": n_q5,
            "cont_recompute_vs_cost_R_max_abs_diff": cont_audit_diff,
            "n_costed_trainval": int(cm.sum()),
        },
        "legs": legs,
        "wave_gate": {
            "passed_legs": passed,
            "killed_legs": killed,
            "partial_legs": partial,
            "futures_only": futures_only,
            "verdict": wave_verdict,
            "note": ("канал проходит гейт, если на Q5∧capacity медиана ≤0.069σ "
                     "и p90 ≤0.10σ; kill: медиана >0.10σ → только фьючерсная "
                     "нога (план строка 482)"),
        },
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    OUT_J.write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                default=str), encoding="utf-8")
    OUT_MD.write_text(render_md(out), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["audit", "legs", "wave_gate",
                                          "payload_sha256"]},
                     ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT_J}\nwrote {OUT_MD}")


def render_md(out: dict) -> str:
    L = []
    L.append("# S2 — cost ladder (SIGNAL-FORGE): per-event cost_R по каналам "
             "исполнения\n")
    L.append(f"- pre-reg: **{out['pre_reg']}**, git `{out['git_sha']}`, "
             f"payload `{out['payload_sha256']}`")
    pr = out["params"]
    L.append(f"- метод: Q5∧capacity (порог {pr['cap_threshold_value']} ₽ = "
             f"4.56·E, notional {pr['notional_factor']}·E), per-event cost_R; "
             f"печать: C={pr['commission_pct_side']}, 2.1 бп фьючерс; "
             f"гейт медиана ≤{pr['median_gate']}σ ∧ p90 ≤{pr['p90_gate']}σ; "
             f"kill медиана >{pr['kill_median']}σ.")
    au = out["audit"]
    L.append(f"- события: train {au['n_train_events']}/val {au['n_val_events']}, "
             f"co-clearing дублей {au['n_co_clearing_dup_trainval']} сохранены "
             f"(parity), secid {au['n_secid']}, месяцы train "
             f"{au['n_month_train']}/val {au['n_month_val']}; 1m прочитано имён "
             f"{au['n_1m_read_ok']}/missing {au['n_1m_missing']}; cont-рефакт == "
             f"cost_R max|diff| {au['cont_recompute_vs_cost_R_max_abs_diff']}; "
             f"test-строк в файле {au['n_test_events_read_but_never_used']} "
             f"(в агрегатах {au['test_events_in_aggregates']}).\n")
    L.append("\n## Гейт каналов (Q5∧capacity, σ-единицы)\n")
    L.append("| канал | модель | n | rate/мес | медиана | p90 | гейт "
             "(med≤0.069 ∧ p90≤0.10) | kill (med>0.10) | вердикт |")
    L.append("|---|---|---:|---:|---:|---:|---|---|---|")
    for leg, v in out["legs"].items():
        g = v["gate"]
        ss = v["cost_R"]
        L.append(f"| {leg} | {v['model']} | {v['n_sample']} | "
                 f"{v['rate_per_month']} | {ss['median'] if v['n_sample']
                 else '—'} | {ss['p90'] if v['n_sample'] else '—'} | "
                 f"{'да' if g['pass'] else 'нет'} | "
                 f"{'да' if v['kill']['median_gt_010'] else 'нет'} | "
                 f"{v['verdict']} |")
    wg = out["wave_gate"]
    L.append(f"\n**Итог:** {wg['verdict']}.")
    L.append(f"Прошло: {wg['passed_legs'] or '—'}; partial: "
             f"{wg['partial_legs'] or '—'}; killed: {wg['killed_legs'] or '—'}; "
             f"futures-only: {wg['futures_only']}.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
