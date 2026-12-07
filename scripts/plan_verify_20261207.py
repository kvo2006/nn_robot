"""Verify (v2, corrected) the arithmetic corridors for PLAN-20261207-goal-path.

Read-only math. v1 used IDEALIZED throughput N_max=slots*21/hold=29 (map/ledger
convention). v2 uses the HONEST greedy fill measured by dd_envelope-DECOMP-W0-s8
(trades/month actually fillable under <=slot / <=1-per-cluster rules), because the
DOLLAR goal spends realized trades, not the idealized cap.

Clean invariant for 9 %/quarter:
    return/q = 3 * F * RISK * EV = GOAL_Q  ->  EV = GOAL_Q/(3*F*RISK) = 7.5/F
    EV = p*(1+B_NET) - 1
  =>  F * ( (1+B_NET)*p - 1 ) >= 7.5      (the one law for precision x fill)
"""
from __future__ import annotations

B_NET = 1.569043
BASE = 0.3699
EITHER = 0.7398
RISK = 0.004
GOAL_Q = 0.09
F_IDEAL = 21.0 / 5.797            # one slot idealized throughput = 3.62/mo

# Honest greedy fill measured (dd-envelope-DECOMP-W0-s8, 8 slots): by nominal target
FILL8 = {8: 5.91, 13: 9.12, 20: 13.35, 30: 17.62}
# 3-slot envelope (DECOMP-W0-s3) — default portfolio cap
FILL3 = {8: 5.56, 13: 7.30, 20: 7.99, 30: 8.05}


def ev(p: float) -> float:
    return p * (1.0 + B_NET) - 1.0


def p_star(fill: float) -> float:
    return (1.0 + GOAL_Q / (3.0 * fill * RISK)) / (1.0 + B_NET)


def q_pct(p: float, fill: float) -> float:
    return 3.0 * fill * RISK * ev(p) * 100.0


def law(p: float, fill: float) -> float:
    return fill * ((1.0 + B_NET) * p - 1.0)   # must be >= 7.5


print("=== THE LAW: F*((1+b_net)*p - 1) >= 7.5  (fill x precision) ===")
print(f"idealized 1-slot throughput = {F_IDEAL:.2f}/mo; 8 slots ideal = {8*F_IDEAL:.1f}/mo")
print("\nHonest fill (dd-envelope s8) and REQUIRED precision to hit 9%/q:")
for nom in (8, 13, 20, 30):
    f = FILL8[nom]
    print(f"  target N={nom:>2}: honest fill {f:5.2f}/mo -> p*={p_star(f):.4f} "
          f"(lift {p_star(f)/BASE-1:+.1%} vs base)")

print("\nFirst-plan error check (idealized N=29 assumed):")
print(f"  p*(29)={p_star(29.0):.4f}  vs honest 8-slot p*(17.62)={p_star(17.62):.4f}  "
      f"-> first plan understated required p by {p_star(17.62)-p_star(29.0):+.3f}")

T_NOW, U_NOW = 0.8421, 0.4978
p_now = T_NOW * U_NOW
print(f"\nCurrent composite p={p_now:.4f} EV={ev(p_now):+.4f}R  "
      f"law@17.62={law(p_now,17.62):.2f} (need 7.5)  law@29={law(p_now,29.0):.2f}")

print("\n=== Corridor at HONEST fill 17.62/mo (8 slots, target 30) ===")
print("   T'   U'    p      EV      %/q     law   reach9%?")
for T in (0.842, 0.90, 0.93, 0.96):
    for U in (0.55, 0.58, 0.60, 0.62):
        p = T * U
        print(f"  {T:.3f} {U:.2f}  {p:.4f}  {ev(p):+.4f}  {q_pct(p,17.62):+6.2f}  "
              f"{law(p,17.62):5.2f}   {'YES' if law(p,17.62)>=7.5 else 'no'}")

print("\n=== Required U' for 9%/q at honest fill 17.62, by T' ===")
for T in (0.842, 0.88, 0.90, 0.93, 0.96):
    print(f"  T'={T:.3f}: U'_req = {p_star(17.62)/T:.4f}")

print("\n=== IF fill is raised (concurrency ADR / shorter hold): required p falls ===")
for f in (17.62, 21.7, 25.0, 29.0):
    print(f"  fill={f:5.2f}/mo -> p*={p_star(f):.4f}  (e.g. T'=0.90 needs U'={p_star(f)/0.90:.3f})")

print("\n=== Cross-check vs envelope 'pstar' rows (must be ~+1.66%/mo @N30/8s) ===")
print(f"  p*(30 nominal)={p_star(30):.4f} EV={ev(p_star(30)):+.4f} "
      f"%/q@fill17.62={q_pct(p_star(30),17.62):+.2f} -> ~{q_pct(p_star(30),17.62)/3:+.2f}%/mo "
      f"(envelope says +1.66%/mo)")

print("\n=== tier-1 paper (per-trade EV>=0.10R, fill-independent) ===")
print(f"  p >= {(1.10)/(1+B_NET):.4f}  (current {p_now:.4f})")
