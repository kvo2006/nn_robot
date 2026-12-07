r"""W3 — композитный потолок условной геометрии (PLAN-20261206b, TRIALS T-20261206-10 аменда).

Read-only fold: после FAIL W1/W2 «структурных выходов условной геометрии из модели» нет,
поэтому W3 свёрнут в честный аналитический потолок из ВСЕХ измеренных и верифицированных
входов (FAIL by construction), а не в прогон модели:

    p   = T'_saw · U'                  точность композита «канал стороны × сторона»
    EV  = p · (1 + b_net) − 1          expectancy в R (той же модели, что decomp_diag.ev_from_p)
    L   = p / base(pooled)             лифт над pooled-базой
    N_min = 7.5 / EV                   сделок/мес для цели 9 %/квартал при риске 0.4 %
    p*  = (1 + 7.5 / N) / (1 + b_net)  требуемая точность при N сделок/мес
    N_max(slots) = slots · 21 / hold   ёмкость по числу слотов (hold 5.8 дн)

Входы — ВЕРИФИЦИРОВАННЫЕ ЧИСЛА предыдущих волн (2/2 и 6/6 PASS; берём как данность из
отчётов, НЕ пересчитываем):
  T'_saw = 0.8421 @13 % val           reports/chop-kill-CHOP-KILL-1.json (W0.5 kill-test, PAIRED)
  U'     = 0.50 (монетка)             W2 FAIL (EXP-20261207-002) -> сторона-монетка
  b_net  = 1.569043325007432          econ-JSON control cell (frozen 1.0/1.65/H30)
  base   = 0.3699 (pooled), either 0.7398   decomp_diag / econ
  DD p5 (слоты 3/4/6/8) = −1.4837/−1.5233/−1.5751/−1.4740 %   dd_envelope (W0)
  p* @ N=10/20/22/29/30 = 0.6812/0.5352/0.5219/0.4899/0.4866
  N_max слоты (hold 5.8): 10.9/14.5/21.7/29.0

ЯКОРЯ fail-fast — «3 независимых пути подтверждения, что селекция-геометрии не спасает»:
  P1: touch_grid econ: max EV клетки = +0.0370 R, n_gate_ok = 278, gate_ok с положительным
      кварталом = 0   (reports/touch-grid-RUN-20261205-touchgrid1-econ.json)
  P2: lift-W4 multigeom argmax-выбор геометрии из 576 клеток: ΔL = +0.0000
      (строка `multigeom-576` в reports/lift-ledger.json, поле d_lift)
  P3: собственный пересчёт экономики контрольной клетки `base_cost_ok · (1+b_net) − 1`
      воспроизводит её же `ev_at_measured_p` в econ-JSON (−0.0548) — валидирует форму EV.

Test не читается никогда: fold оперирует только константами и чистой арифметикой (нет
дата-загрузки тестовых строк; единственные file-inputs — econ-JSON и lift-ledger.json).

Детерминизм: чистая арифметика + json.dumps(sort_keys=True); run_id вне payload. Два
прогона с разными run-id -> байт-идентичные JSON (sha256 отчёт), кроме имени файла и
полей run_id/времени.

Вердикт (pre-registered аменда, TRIALS T-10):
  FAIL by construction, если p < p* при ВСЕХ N из {10,20,22,29,30} И N_min > N_max(8 слотов).
  Волна принимается по честности фолда (числа сходятся с 3 независимыми путями).

Запуск:
    .\scripts\run.ps1 scripts\geom_fold.py --run-id W3FOLD-<id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]

ECON_DEFAULT = ROOT / "reports" / "touch-grid-RUN-20261205-touchgrid1-econ.json"
LEDGER_DEFAULT = ROOT / "reports" / "lift-ledger.json"
OUT_DEFAULT = ROOT / "reports"

# --- верифицированные входы (2/2 и 6/6 PASS; константы с провенансом) ---------------
T_SAW = 0.8421052631578947       # W0.5 kill-test @13 % val (chop-kill-CHOP-KILL-1 verdict)
U_COIN = 0.50                    # W2 FAIL -> сторона-монетка (EXP-20261207-002)
B_NET = 1.569043325007432        # control cell econ-JSON (frozen 1.0/1.65/H30)
BASE_POOLED = 0.3698888174216668 # decomp/econ pooled base
EITHER = 0.7397776348433336      # either (потолок стороны)
HOLD = 5.797024297024297         # control cell hold (дней), econ-JSON
TRADING_DAYS = 21.0
RISK_PER_TRADE = 0.004           # 0.4 % риска на сделку
E_REQ = 7.5                      # R за квартал, нужных для 9 %/кв при 0.4 %/сделку

# требуемая точность по N (формула), слоты (N_max), DD p5 (W0) — верифицированы
P_STAR_N = (10, 20, 22, 29, 30)
N_MAX_SLOTS = {3: 10.9, 4: 14.5, 6: 21.7, 8: 29.0}
DD_P5_SLOTS = {3: -1.4837, 4: -1.5233, 6: -1.5751, 8: -1.4740}

# якоря 3 независимых путей
ANCHOR_P1_MAX_EV = 0.0370
ANCHOR_P1_GATE_OK = 278
ANCHOR_P1_POS_QUARTER = 0
ANCHOR_P2_DLIFT = 0.0
ANCHOR_P3_CTRL_EV = -0.05475617218706896  # econ control ev_at_measured_p


# ---------------------------------------------------------------------------
# Чистые функции (без IO; никакого RNG — полный байт-детерминизм)
# ---------------------------------------------------------------------------


def composite_p(t_prime: float, u_prime: float) -> float:
    """Точность композита: `p = T' · U'`."""
    return float(t_prime) * float(u_prime)


def ev_from_p(p: float, b_net: float = B_NET) -> float:
    """EV_R = p·(1+b_net) − 1 (та же модель, что decomp_diag.ev_from_p)."""
    return float(p * (1.0 + b_net) - 1.0)


def lift_from_p(p: float, base: float = BASE_POOLED) -> float:
    """Лифт композита над pooled-базой: `L = p / base`."""
    return float(p / base)


def n_min_from_ev(ev: float, target_r: float = E_REQ) -> float:
    """N_min = 7.5/EV (EV<=0 -> inf — цель недостижима ни при какой частоте)."""
    return float("inf") if ev <= 0 else float(target_r / ev)


def p_star(n: float, b_net: float = B_NET) -> float:
    """Требуемая точность: `p* = (1+7.5/N)/(1+b_net)`."""
    return float((1.0 + E_REQ / n) / (1.0 + b_net))


def n_max_for_slots(slots: int, hold: float = HOLD) -> float:
    """Ёмкость по слотам: `slots · 21 / hold` (hold 5.8 дн)."""
    return float(slots * TRADING_DAYS / hold)


def quarter_pct(ev: float, n: float) -> float:
    """Денежная цель %/кв при EV в R и N сделок/мес: `100·0.4%·3N·EV` (в проц. пунктах)."""
    return float(100.0 * RISK_PER_TRADE * 3.0 * n * ev)


def t_prime_required(p_target: float, u_prime: float) -> float:
    """Нужный T' при стороне-монетке: `T'_req = p* / U'` (>1 => недостижимо)."""
    return float(p_target / u_prime)


def composite_matrix(t_primes: Sequence[float], u_primes: Sequence[float],
                     base: float = BASE_POOLED, b_net: float = B_NET) -> list[dict[str, Any]]:
    """Таблица p(T',U'): p, EV_R, L, N_min, %/кв при N=29 (8 слотов) и N=20."""
    rows: list[dict[str, Any]] = []
    for tp in t_primes:
        for up in u_primes:
            p = composite_p(tp, up)
            ev = ev_from_p(p, b_net)
            nm = n_min_from_ev(ev)
            rows.append({
                "T_prime": round(float(tp), 4),
                "U_prime": round(float(up), 4),
                "precision": round(p, 4),
                "EV_R": round(ev, 4),
                "L": round(lift_from_p(p, base), 4),
                "N_min": None if math.isinf(nm) else round(nm, 2),
                "quarter_pct_N29": round(quarter_pct(ev, 29.0), 3),
                "quarter_pct_N20": round(quarter_pct(ev, 20.0), 3),
            })
    return rows


def coin_requirement_table(
    ns: Sequence[int] = P_STAR_N, u_prime: float = U_COIN,
    b_net: float = B_NET,
) -> list[dict[str, Any]]:
    """«Что при каком T'·U' нужно»: T'_req при монетке для каждой N (p*)."""
    out = []
    for n in ns:
        ps = p_star(n, b_net)
        out.append({
            "N": int(n), "p_star": round(ps, 4),
            "T_prime_req_at_coin": round(t_prime_required(ps, u_prime), 4),
            "feasible": bool(t_prime_required(ps, u_prime) <= 1.0),
        })
    return out


def slots_capacity_table(b_net: float = B_NET) -> list[dict[str, Any]]:
    """N_max по слотам vs p* в точке N_max и DD p5 (W0) — справочная полка."""
    out = []
    for slots in (3, 4, 6, 8):
        nmax = n_max_for_slots(slots)
        out.append({
            "slots": slots,
            "N_max": round(nmax, 2),
            "p_star_at_Nmax": round(p_star(nmax, b_net), 4),
            "dd_p5_pct": DD_P5_SLOTS[slots],
            "dd_pass_ge_minus3": bool(DD_P5_SLOTS[slots] >= -3.0),
        })
    return out


def required_slots(n: float, hold: float = HOLD) -> tuple[int, float]:
    """Минимальное число слотов, вмещающее N сделок/мес, и его N_max (`N_max = slots·21/hold`)."""
    for slots in (3, 4, 6, 8):
        nmax = n_max_for_slots(slots, hold)
        if n <= nmax:
            return slots, nmax
    return 8, n_max_for_slots(8, hold)


def verdict(p: float, ev: float, n_min: float,
            ns: Sequence[int] = P_STAR_N, b_net: float = B_NET,
            n_max_opt: float = N_MAX_SLOTS[8]) -> dict[str, Any]:
    """Pre-registered вердикт аменды T-10.

    FAIL by construction, если:
      - p < p* при ВСЕХ N из P_STAR_N (цель недостижима ни при одной частоте), и
      - N_min > N_max(8 слотов) (даже максимальная ёмкость не тянет требуемую частоту).
    """
    ps_vals = {int(n): p_star(n, b_net) for n in ns}
    below_all = all(p < ps_vals[int(n)] for n in ns)
    over_capacity = n_min > n_max_opt
    result = "FAIL by construction" if (below_all and over_capacity) else "not-fail (unexpected)"
    margin = {str(int(n)): round(ps_vals[int(n)] - p, 4) for n in ns}
    return {
        "result": result,
        "p_composite": round(p, 4),
        "EV_R": round(ev, 4),
        "N_min": None if math.isinf(n_min) else round(n_min, 2),
        "p_star_by_N": {str(k): round(v, 4) for k, v in ps_vals.items()},
        "p_below_pstar_all_N": below_all,
        "N_min_gt_Nmax_8slots": over_capacity,
        "N_max_8slots": n_max_opt,
        "margin_pstar_minus_p": margin,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        import subprocess
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


def load_econ(path: Path) -> dict[str, Any]:
    """econ-JSON: max-EV клетка, n_gate_ok, gate_ok с +кварталом, control cell."""
    d = json.loads(path.read_text(encoding="utf-8"))
    cells = d["cells"]
    evs = [(float(c.get("ev_at_measured_p")), c) for c in cells
           if isinstance(c.get("ev_at_measured_p"), (int, float))
           and math.isfinite(float(c.get("ev_at_measured_p")))]
    evs.sort(key=lambda t: -t[0])
    max_ev = evs[0][0] if evs else float("nan")
    max_cell = evs[0][1] if evs else {}
    gate_ok = [c for c in cells if c.get("gate_ok")]
    pos_q = [c for c in gate_ok if c.get("returns_quarter_pct", -1.0) > 0.0]
    ctrl = d.get("control_cell_train_val", {})
    src = (ctrl.get("rows")[0] if isinstance(ctrl.get("rows"), list) and ctrl.get("rows")
           else ctrl)
    return {
        "n_cells": len(cells),
        "n_gate_ok": len(gate_ok),
        "n_gate_ok_positive_quarter": len(pos_q),
        "max_ev_all": max_ev,
        "max_cell": max_cell,
        "control": dict(src) if isinstance(src, dict) else {},
    }


def load_w4_dlift(path: Path) -> float:
    """ΔL строки `multigeom-576` из lift-ledger.json (если нет — ожидаем отсутствие)."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    for r in rows:
        if r.get("wave") == "W4" and "multigeom" in str(r.get("channel", "")):
            return float(r.get("d_lift", float("nan")))
    return float("nan")


def render_md(env: Mapping[str, Any], run_id: str) -> str:
    def f(x: Any, nd: int = 4) -> str:
        return "—" if x is None else f"{float(x):.{nd}f}"

    L: list[str] = [
        "# W3 — композитный fold условной геометрии (PLAN-20261206b, T-20261206-10 аменда)",
        "",
        f"read-only (test не читается: fold оперирует только верифицированными константами) · "
        f"run {run_id} (payload без run_id, детерминизм ×2 байт) · вердикт "
        f"**{env['verdict']['result']}**",
        "",
        "## 1. Входы (верифицированы 2/2 и 6/6 PASS, не пересчитывались)",
        f"- T'_saw (W0.5 kill-test @13 % val) = **{env['inputs']['T_prime_saw']:.4f}**",
        f"- U' (W2 FAIL → сторона-монетка) = **{env['inputs']['U_prime']:.4f}**",
        f"- b_net (control cell 1.0/1.65/H30) = **{env['inputs']['b_net']:.4f}**",
        f"- base pooled = {env['inputs']['base']:.4f} · either = {env['inputs']['either']:.4f}",
        f"- hold {env['inputs']['hold']:.3f} дн → N_max слоты "
        f"{' / '.join(f'{s}:{n:.1f}' for s, n in env['inputs']['n_max_slots'].items())}",
        "",
        "## 2. Композитный потолок (p = T'·U')",
        "",
        f"- **p = {env['composite']['precision']:.4f}**  (0.8421 × 0.50)",
        f"- **EV = p·(1+b_net) − 1 = {env['composite']['EV_R']:+.4f}R**",
        f"- **L = p/base = {env['composite']['L']:.4f}**",
        f"- **N_min = 7.5/EV = {f(env['composite']['N_min'], 1)}/мес**",
        f"- **% /кв @ N=29 = {env['composite']['quarter_pct_N29']:+.3f}** "
        f"(@ N=20: {env['composite']['quarter_pct_N20']:+.3f})",
        "",
        "## 3. Сравнение с p* по N",
        "",
        "| N/мес | p* = (1+7.5/N)/(1+b_net) | p* − p(0.421) | N_max (слоты) |",
        "|---|---:|---:|---:|",
    ]
    for n in env["verdict"]["p_star_by_N"]:
        pstar = env["verdict"]["p_star_by_N"][n]
        margin = env["verdict"]["margin_pstar_minus_p"][n]
        nmax = required_slots(int(n))[1]
        L.append(f"| {n} | **{pstar:.4f}** | {margin:+.4f} | {nmax:.1f} |")
    v = env["verdict"]
    L += [
        "",
        f"**p < p* при ВСЕХ N: {str(v['p_below_pstar_all_N']).lower()}** · "
        f"**N_min {f(v['N_min'],1)} > N_max(8 слотов) {v['N_max_8slots']:.1f}: "
        f"{str(v['N_min_gt_Nmax_8slots']).lower()}** ⇒ **{v['result']}**.",
        "",
        "## 4. Таблица p(T', U') (композит; EV_R, L, N_min, %/кв)",
        "",
        "| T' | U' | p | EV_R | L | N_min/мес | %/кв@N29 | %/кв@N20 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in env["matrix"]:
        L.append(f"| {r['T_prime']:.4f} | {r['U_prime']:.4f} | {r['precision']:.4f} | "
                 f"{r['EV_R']:+.4f} | {r['L']:.4f} | {f(r['N_min'], 1)} | "
                 f"{r['quarter_pct_N29']:+.3f} | {r['quarter_pct_N20']:+.3f} |")
    L += [
        "",
        "## 5. Что при каком T'·U' нужно (T'_req при стороне-монетке)",
        "",
        "| N/мес | p* | T'_req = p*/0.50 | достижимо (≤1.0) |",
        "|---|---:|---:|---|",
    ]
    for r in env["coin_requirement"]:
        L.append(f"| {r['N']} | {r['p_star']:.4f} | {r['T_prime_req_at_coin']:.4f} | "
                 f"{'да' if r['feasible'] else 'нет (>1 — недостижимо)'} |")
    L += [
        "",
        "## 6. Слоты и DD-оболочка (W0; под p*@N30)",
        "",
        "| слоты | N_max | p* @ N_max | DD p5 %, p*@N30 | DD ≥ −3 % |",
        "|---|---:|---:|---:|---|",
    ]
    for r in env["capacity"]:
        L.append(f"| {r['slots']} | {r['N_max']:.2f} | {r['p_star_at_Nmax']:.4f} | "
                 f"{r['dd_p5_pct']:.4f} | {'да' if r['dd_pass_ge_minus3'] else 'нет'} |")
    L += [
        "",
        "## 7. Независимые 3 пути подтверждения «селекция-геометрии не спасает»",
        "",
        f"- **P1 (touch_grid econ):** max EV клетки = **+{env['paths']['P1_max_ev']:.4f}R** "
        f"(0.75/3.0/H60), n_gate_ok = {env['paths']['P1_n_gate_ok']}, "
        f"gate_ok с положительным кварталом = **{env['paths']['P1_pos_quarter']}** "
        f"→ из геометрии больше не выжать.",
        f"- **P2 (lift-W4 multigeom):** argmax-выбор геометрии из 576 клеток даёт "
        f"**ΔL = {env['paths']['P2_dlift']:+.4f}** (prec_ctrl_same == precision) → "
        f"выбор геометрии не добавляет лифта над frozen-контролем.",
        f"- **P3 (свой пересчёт экономики контрольной клетки):** "
        f"`base_cost_ok·(1+b_net) − 1` = **{env['paths']['P3_ctrl_ev_recomputed']:+.4f}R** "
        f"vs econ `ev_at_measured_p` **{env['paths']['P3_ctrl_ev_econ']:+.4f}R** "
        f"(Δ {env['paths']['P3_delta']:+.6f}) → модель EV `p·(1+b_net)−1` валидна.",
        "",
        f"**Пути сходятся: {str(env['paths']['converged']).lower()}** (якоря 0 mismatch).",
        "",
        "## 8. Входные файлы (sha256)",
        f"- econ `{env['input_hashes']['econ']}`",
        f"- ledger `{env['input_hashes']['ledger']}`",
        "",
        f"- git {env['git_sha']}",
    ]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--econ", type=Path, default=ECON_DEFAULT)
    ap.add_argument("--ledger", type=Path, default=LEDGER_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)

    econ = load_econ(args.econ)
    dlift = load_w4_dlift(args.ledger)

    # --- якоря fail-fast ---------------------------------------------------
    anchor_fail: list[str] = []
    def check(name: str, cond: bool, got: Any, want: Any, tol: float | None = None) -> None:
        if not cond:
            anchor_fail.append(f"{name}: got {got} want {want}"
                               + (f" ± {tol}" if tol is not None else ""))
    # входы
    check("T_prime_saw", abs(T_SAW - 0.8421) <= 1e-4, T_SAW, 0.8421)
    check("U_prime", abs(U_COIN - 0.50) <= 1e-9, U_COIN, 0.50)
    check("b_net", abs(B_NET - 1.569043325007432) <= 1e-9, B_NET, 1.5690433)
    check("base", abs(BASE_POOLED - 0.3699) <= 5e-4, BASE_POOLED, 0.3699)
    check("either", abs(EITHER - 0.7398) <= 5e-4, EITHER, 0.7398)
    for n in P_STAR_N:
        got = p_star(n)
        want = (1.0 + E_REQ / n) / (1.0 + B_NET)
        check(f"p_star@{n}", abs(got - want) <= 1e-12, got, want)
    for s, nwant in N_MAX_SLOTS.items():
        gotn = n_max_for_slots(s)
        check(f"n_max_slots@{s}", round(gotn, 1) == nwant, round(gotn, 1), nwant)
    # пути 1-3
    check("P1_max_ev", econ["n_cells"] == 576 and abs(econ["max_ev_all"] - ANCHOR_P1_MAX_EV) <= 6e-4,
          econ["max_ev_all"], ANCHOR_P1_MAX_EV)
    check("P1_n_gate_ok", econ["n_gate_ok"] == ANCHOR_P1_GATE_OK, econ["n_gate_ok"], ANCHOR_P1_GATE_OK)
    check("P1_pos_quarter", econ["n_gate_ok_positive_quarter"] == ANCHOR_P1_POS_QUARTER,
          econ["n_gate_ok_positive_quarter"], ANCHOR_P1_POS_QUARTER)
    check("P2_dlift", math.isfinite(dlift) and abs(dlift - ANCHOR_P2_DLIFT) <= 1e-9, dlift, ANCHOR_P2_DLIFT)

    # composite
    p = composite_p(T_SAW, U_COIN)
    ev = ev_from_p(p)
    lift = lift_from_p(p)
    nm = n_min_from_ev(ev)
    check("p_composite", abs(p - 0.42105263157894735) <= 1e-9, p, 0.421)          # noqa: PLR2004
    check("ev_composite", abs(ev - 0.08170245263470832) <= 1e-9, ev, 0.082)       # noqa: PLR2004
    check("lift_composite", abs(lift - 1.1383221437023188) <= 1e-9, lift, 1.138)  # noqa: PLR2004
    check("n_min", abs(nm - 91.79650987385288) <= 1e-6, nm, 91.8)                 # noqa: PLR2004

    # P3: собственный пересчёт EV контрольной клетки
    ctrl_b = econ["control"].get("base_cost_ok")
    ctrl_bn = econ["control"].get("b_net", B_NET)
    ctrl_ev_econ = econ["control"].get("ev_at_measured_p", float("nan"))
    ok3 = isinstance(ctrl_b, (int, float)) and math.isfinite(float(ctrl_b))
    ctrl_ev_own = float(ctrl_b) * (1.0 + float(ctrl_bn)) - 1.0 if ok3 else float("nan")
    check("P3_ctrl_ev", ok3 and math.isfinite(ctrl_ev_own)
          and abs(ctrl_ev_own - ANCHOR_P3_CTRL_EV) <= 2e-3,
          ctrl_ev_own, ANCHOR_P3_CTRL_EV)

    vd = verdict(p, ev, nm)

    env = {
        "inputs": {
            "T_prime_saw": T_SAW, "U_prime": U_COIN, "b_net": B_NET,
            "base": BASE_POOLED, "either": EITHER, "hold": HOLD,
            "n_max_slots": N_MAX_SLOTS,
        },
        "composite": {
            "precision": p, "EV_R": ev, "L": lift, "N_min": nm,
            "quarter_pct_N29": quarter_pct(ev, 29.0),
            "quarter_pct_N20": quarter_pct(ev, 20.0),
        },
        "matrix": composite_matrix(
            (0.7398, 0.80, 0.8421, 0.85, 0.90, 0.97, 1.00),
            (0.50, 0.53, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00),
        ),
        "coin_requirement": coin_requirement_table(),
        "capacity": slots_capacity_table(),
        "verdict": vd,
        "paths": {
            "P1_max_ev": econ["max_ev_all"],
            "P1_n_gate_ok": econ["n_gate_ok"],
            "P1_pos_quarter": econ["n_gate_ok_positive_quarter"],
            "P2_dlift": dlift,
            "P3_ctrl_ev_recomputed": ctrl_ev_own,
            "P3_ctrl_ev_econ": ctrl_ev_econ,
            "P3_delta": (ctrl_ev_own - ctrl_ev_econ) if math.isfinite(ctrl_ev_own) else None,
            "converged": not anchor_fail,
        },
        "anchors": [] if not anchor_fail else anchor_fail,
        "input_hashes": {"econ": _sha256_file(args.econ), "ledger": _sha256_file(args.ledger)},
        "git_sha": _git_sha(),
    }
    env["inputs"]["p_star"] = {str(n): round(p_star(n), 4) for n in P_STAR_N}
    env["inputs"]["dd_p5_slots"] = DD_P5_SLOTS

    if anchor_fail:
        print("ANCHOR MISMATCH:", "; ".join(anchor_fail), file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    jp = args.out / f"geom-fold-{args.run_id}.json"
    mp = args.out / f"geom-fold-{args.run_id}.md"
    payload = json.dumps(env, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    jp.write_text(payload, encoding="utf-8")
    mp.write_text(render_md(env, args.run_id), encoding="utf-8")
    print(f"geom-fold -> {jp}  sha256 {_sha256_file(jp)}")
    print(f"md         -> {mp}")
    print(f"verdict: {vd['result']}  (p {p:.4f} < p* при любом N; N_min {nm:.1f} ≫ N_max {N_MAX_SLOTS[8]:.1f})")
    print(f"anchors ok: 0 mismatch" if not anchor_fail else f"anchors: {len(anchor_fail)} mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
