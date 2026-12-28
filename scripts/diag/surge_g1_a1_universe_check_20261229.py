"""A1-independent live rebuild of the G1 tradable universe (PLAN-20261229-goal3).

Read-only: T-Invest InstrumentsService/Shares (env token) + ISS TQBR liquidity,
intersected with the panel secids (battery `_shared()`). Compares against the
frozen artifact `data/reference/tradable_universe/RUN-20261228-g1/universe.csv`
and the report lists.

No test-period access: panel ends 2025-04-23 (n_test=0, ADR-0044).
"""
from __future__ import annotations

import json
import sys
import urllib.request
from importlib.util import spec_from_file_location, module_from_spec

import numpy as np
import pandas as pd

from nn_robot.data.tinkoff_rest import TinkoffRestClient
from nn_robot.data.transport import make_ssl_context

LIQ_MIN_RUB = 50e6
ISS_URL = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/"
           "TQBR/securities.json?iss.only=securities,marketdata&iss.meta=off")
FROZEN_CSV = ("D:/Projects/nn_robot/data/reference/tradable_universe/"
              "RUN-20261228-g1/universe.csv")
REPORT = "D:/Projects/nn_robot/reports/g1-tradable-20261229.json"


def panel_secids():
    """Панель 153 имён через батарею (read-only, кэш)."""
    spec = spec_from_file_location(
        "cand2_battery",
        "D:/Projects/nn_robot/scripts/diag/surge_cand2_accept_20261228.py")
    mod = module_from_spec(spec)
    sys.modules["cand2_battery"] = mod
    spec.loader.exec_module(mod)
    mod._SCORE_PATH = "D:/Projects/nn_robot/reports/surge-cand3-gbdt70.S.npz"
    mod._shared.cache_clear()
    sh = mod._shared()
    return [str(s) for s in sh["panel"].secids], sh


def main() -> int:
    cli = TinkoffRestClient()
    resp = cli._request("POST", "InstrumentsService/Shares",
                        body={"instrumentStatus": "INSTRUMENT_STATUS_BASE"})
    shares = pd.DataFrame((resp or {}).get("instruments", []))
    tqbr = shares[shares["classCode"] == "TQBR"].copy()
    tqbr["requiredTests_n"] = tqbr["requiredTests"].map(
        lambda v: len(v) if isinstance(v, list) else 0)

    ctx = make_ssl_context()
    with urllib.request.urlopen(
            urllib.request.Request(ISS_URL, headers={"User-Agent": "nn_robot"}),
            context=ctx, timeout=30) as r:
        js = json.load(r)
    sec = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
    md = pd.DataFrame(js["marketdata"]["data"], columns=js["marketdata"]["columns"])
    df = sec.merge(md[["SECID", "VALTODAY"]], on="SECID", how="left")
    df["valtoday"] = pd.to_numeric(df["VALTODAY"], errors="coerce")
    liquid = set(df.loc[df["valtoday"] >= LIQ_MIN_RUB, "SECID"].astype(str))

    secids, _ = panel_secids()
    pset = set(secids)

    navail = (tqbr["apiTradeAvailableFlag"].astype(bool)
              & (~tqbr["forQualInvestorFlag"].astype(bool))
              & (tqbr["requiredTests_n"] == 0))
    t = set(tqbr.loc[navail, "ticker"].astype(str))
    sb = set(tqbr.loc[navail & tqbr["shortEnabledFlag"].astype(bool),
                      "ticker"].astype(str))
    live_tradable = sorted(pset & t & {str(x) for x in liquid})
    live_shortable = sorted(pset & sb & {str(x) for x in liquid})

    frozen = pd.read_csv(FROZEN_CSV)
    f_short = set(frozen.loc[frozen["in_shortable"] == 1, "secid"].astype(str))
    f_trad = set(frozen.loc[frozen["in_tradable"] == 1, "secid"].astype(str))

    report = json.load(open(REPORT, encoding="utf-8"))
    r_short = set(report["universe"]["shortable"])
    r_trad = set(report["universe"]["tradable"])

    def diff(a, b, name):
        only_a = sorted(a - b)
        only_b = sorted(b - a)
        print(f"{name}: live={len(a)} frozen={len(b)} "
              f"only_in_live={len(only_a)} only_in_frozen={len(only_b)}")
        if only_a:
            print("  only_in_live:", only_a)
        if only_b:
            print("  only_in_frozen:", only_b)
        return only_a, only_b

    print("panel secids:", len(secids), "dup:", len(secids) != len(set(secids)))
    print("live TQBR from T-Invest:", len(tqbr),
          "| liquid ISS:", len(liquid),
          "| tradable(intersect):", len(live_tradable),
          "| shortable(intersect):", len(live_shortable))
    print("frozen tradable:", len(f_trad), "frozen shortable:", len(f_short))
    print("report tradable:", len(r_trad), "report shortable:", len(r_short))

    print("\n-- vs frozen --")
    diff(set(live_shortable), f_short, "shortable")
    diff(set(live_tradable), f_trad, "tradable")
    print("\n-- vs report lists (should be identical to frozen) --")
    diff(set(live_shortable), set(r_short), "shortable(report)")
    diff(set(live_tradable), set(r_trad), "tradable(report)")

    print("\n-- invariants --")
    print("frozen shortable >= 40:", len(f_short) >= 40)
    print("frozen tradable >= 40:", len(f_trad) >= 40)
    print("frozen shortable subset of panel:", f_short <= pset)
    print("frozen tradable subset of panel:", f_trad <= pset)
    print("frozen dup shortable:", len(f_short) != len(set(f_short)))
    print("long_only (frozen trad - short):",
          sorted(f_trad - f_short))

    print("\n-- arithmetic r_w = (mean+cost)/T*100, c = cost/T*100, omega --")
    R = report["results"]
    short_oracle_rw = R["oracle_Ybook|shortable"]["r_w_bp"]
    for k in ("gbdt70|shortable", "gbdt70|tradable", "mlp70|shortable",
              "cand2_chain|shortable", "oracle_Ybook|shortable"):
        d = R[k]
        T = d["turnover_T_Nav_per_month"]
        mean, cost = d["mean_pct"], d["cost"]
        rw_calc = (mean + cost) / T * 100
        c_calc = (cost) / T * 100
        rw_delta = abs(rw_calc - d["r_w_bp"])
        c_delta = abs(c_calc - d["c_bp"])
        print(f"{k}: r_w calc={rw_calc:.2f} rep={d['r_w_bp']} "
              f"|d|={rw_delta:.4f} (<=0.011: {rw_delta <= 0.011}) | "
              f"c calc={c_calc:.2f} rep={d['c_bp']} |d|={c_delta:.4f}")
    for k in ("gbdt70|shortable", "gbdt70|tradable", "mlp70|shortable"):
        d = R[k]
        omega = d["r_w_bp"] / short_oracle_rw * 100
        print(f"omega {k}: calc={omega:.2f} rep={d.get('omega_pct_rw')} "
              f"delta={abs(omega - d.get('omega_pct_rw', -1)):.3f}")

    print("\n-- invariants: n_test / BELU / risk_cap_nav / q-gate / panel max date --")
    print("n_test_read:", report["n_test_read"], "| noBELU:", report["noBELU"],
          "| risk_cap_nav:", report["risk_cap_nav"], "| val_end:", report["val_end"])
    print("report universe_sha256:", report["universe"]["universe_sha256"])
    _, sh = panel_secids()
    maxday = str(pd.to_datetime(np.asarray(sh["panel"].hidx)).max().date())
    test_days = int(sum(1 for d0 in set(sh["panel"].slot_day)
                        if pd.Timestamp(d0) > pd.Timestamp("2025-04-23")))
    print("panel max slot datetime:", maxday,
          "| slots-days > 2025-04-23 (must be 0):", test_days)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
