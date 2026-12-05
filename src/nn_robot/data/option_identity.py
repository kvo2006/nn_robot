"""Option identity plane -- SECID -> (strike, type, expiry, asset) for the O_*
block (PLAN-20261204 step 2, ADR-0023, docs/architecture/options-o-block.md §2).

Scheme (measured live 2026-12-04 -- see also the build script's cross-report):

- The descriptions-history endpoint has no statics and the *live* ROPD listing
  covers only currently-listed series. However the options-history lake uses
  the compressed SECID codes ``<asset letters><strike digits><L1><L2><Y>``
  (3-char tail, e.g. ``Si51250BC9``) or ``<...><L1><L2><Y><X>`` (4-char tail,
  e.g. ``Si68750BN1A``, trailing letter = sub-series/week marker, ignored).
- The code was **bulk verified** against per-SECID descriptions (STRIKE/
  OPTIONTYPE/SHORTNAME ``M<YYMMDD>``) on 30+ live + delisted samples across
  2019-2026: ``strike = int(digits)`` (20/20 exact), ``type = L2-second-letter
  rule`` (A-L call / M-Z put, 0 violations on all ~9.5k our-asset live rows),
  ``month = L2 second-letter offset`` (A/M=Jan .. L/X=Dec; ``by 2nd letter``
  cross-tab of the live register shows exactly one month per letter, verified
  on 15+ distinct expiries incl. 2019-2026), ``year = trailing digit`` +
  resolution.
- The full ``SHORTNAME`` format with '.'/'-' (e.g. ``Si-6.19M200619CA52000``,
  ``CNY-12.26M171226CA10.25``) appears only as the description's SHORTNAME,
  not as a lake SECID. Decimal-strike lake SECIDs (``Si84.5CI6``, ~1.4k of Si)
  and any '. ' code do NOT bulk-decode -> description fallback (bounded).
- The expiry DAY is not in the code: for delisted series it is taken from the
  series' last TRADEDATE in the lake; the decoder (month + year) is used as a
  consistency check and, for series truncated by the ingest window or with a
  month mismatch, the description endpoint provides the exact contract expiry.

Pure module: no network/I/O; deterministic pure functions only.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

# Expiry in SHORTNAME: ``M<DDMMYY>`` monthly (Si-12.23M211223PA72500) or
# ``P<DDMMYY>`` weekly (SiP090125CE100.5); the type letter C/P follows. The date
# is DAY-MONTH-YEAR (DDMMYY), *not* YYMMDD -- verified 2026-12-04 against the
# independent SECID decoder on both formats: Si72500BX3 -> M211223 = 2023-12-21
# (BX=Dec-2023 put), Si51250BC9 -> M210319 = 2019-03-21 (BC=Mar-2019 call),
# Si86500BS6A -> M020726 = 2026-07-02 (BS=Jul-2026 put), Si100.5CA5B ->
# P090125 = 2025-01-09 (CA=Jan-2025 call, FRSTTRADE 2024-12-18).
_SHORTNAME_EXPIRY_RE = re.compile(r"(?:M|P)(\d{6})")
_SHORTNAME_TYPE_RE = re.compile(r"(?:M|P)\d{6}([CP])")
# Compressed option SECIDs (options-history lake), 3-char tail
# ``<prefix><strike digits><L1><L2><Y>`` (Si51250BC9) or 4-char tail
# ``<...><L1><L2><Y><X>`` (Si68750BN1A; trailing sub-series letter ignored).
# Decimal-strike SECIDs (contain '.' anywhere) or full-format codes are None.
_SECID_TAIL_RE = re.compile(r"^(.*?)(\d+)([A-Z]{2})(\d)([A-Z])?$")

# F4 asset -> ISS ASSETCODE (mirrors options_ingest.OPTIONS_ASSETCODE).
OPTIONS_ASSETCODE: dict[str, str] = {
    "Si": "Si", "RI": "RTS", "BR": "BR", "GD": "GOLD", "SV": "SILV",
    "SR": "SBRF", "GZ": "GAZR", "EU": "EU", "AF": "AFLT", "LK": "LKOH",
    "CR": "CNY", "NA": "NASD", "SF": "SPYF",
}
ASSET_BY_ASSETCODE: dict[str, str] = {v: k for k, v in OPTIONS_ASSETCODE.items()}

# Option-subscribed F4 assets (PT/PD/MMI = none -> O_* all-NaN by contract).
OPTIONS_ASSETS: list[str] = list(OPTIONS_ASSETCODE)


def parse_shortname_expiry(shortname: str | None) -> date | None:
    """Expiry date from SHORTNAME ``M<DDMMYY>``/``P<DDMMYY>`` (else None).

    The 6 digits are DAY-MONTH-YEAR (DDMMYY), not YYMMDD -- verified against the
    independent SECID decoder (Si72500BX3 -> M211223 = 2023-12-21; Si51250BC9 ->
    M210319 = 2019-03-21; Si100.5CA5B -> P090125 = 2025-01-09).
    """
    if not shortname:
        return None
    m = _SHORTNAME_EXPIRY_RE.search(str(shortname))
    if not m:
        return None
    digits = m.group(1)
    try:
        return date(int("20" + digits[4:6]), int(digits[2:4]), int(digits[0:2]))
    except ValueError:
        return None


def parse_shortname_type(shortname: str | None) -> str | None:
    """Option type C/P from SHORTNAME (right after the expiry date)."""
    if not shortname:
        return None
    m = _SHORTNAME_TYPE_RE.search(str(shortname))
    return m.group(1) if m else None


def str_to_float(value: Any) -> float | None:
    """Coerce an ISS string number to float, None on garbage."""
    if value is None:
        return None
    try:
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return None


def decode_secid_tail(secid: str) -> tuple[str | None, str | None, str | None]:
    """Best-effort SECID tail per spec §2 (integer-strike assets only).

    Matches both the 3-char tail (``Si51250BC9`` -> ("51250", "BC", "9")) and
    the 4-char tail (``Si68750BN1A`` -> ("68750", "BN", "1")); the trailing
    sub-series letter of the 4-char format is ignored. Returns ``(strike_digits,
    letters12, year_digit)`` or (None, None, None) for SECIDs whose structure
    deviates (decimal strikes with '.', full-format codes, garbage). Used for
    the decoder-vs-description validation report.
    """
    if not secid:
        return None, None, None
    s = str(secid)
    if "." in s:  # decimal-strike / full-format codes never bulk-decode
        return None, None, None
    m = _SECID_TAIL_RE.match(s)
    if not m:
        return None, None, None
    digits, letters, year = m.group(2), m.group(3), m.group(4)
    if not digits.isdigit():
        return None, None, None
    return digits, letters, year


def decode_secid_month_type(letters: str | None) -> tuple[int | None, str | None]:
    """Decode ``L1L2`` to ``(expiry_month 1-12, type C/P)`` from the 2nd letter.

    Measured 2026-12-04: the second letter's position is the contract month --
    A=Jan..L=Dec for calls, M=Jan..X=Dec for puts (a clean 12/12 split; the
    live-register cross-tab ``by 2nd letter`` maps each letter to exactly one
    month, and 15+ desc SHORTNAME expiries across 2019-2026 match). The first
    letter is an invariant series/generation code, not part of month/type.
    """
    if not letters or len(letters) < 2:
        return None, None
    second = letters[1]
    if "A" <= second <= "L":
        month = ord(second) - ord("A") + 1
        typ = "C"
    elif "M" <= second <= "X":
        month = ord(second) - ord("M") + 1
        typ = "P"
    else:
        return None, None
    return month, typ


def decode_secid_full(secid: str | None) -> dict[str, Any]:
    """Full bulk decode of a compressed lake SECID (monotonic, PIT-safe).

    Returns a dict with ``ok`` plus ``strike``/``type``/``month``/``year_digit``
    /``letters``; ``ok=False`` for decimal-strike ('.'), full-format, empty or
    non-conforming codes (those must go through the description endpoint).
    """
    base: dict[str, Any] = {"ok": False, "strike": None, "type": None,
                            "month": None, "year_digit": None,
                            "letters": None, "decimal": False}
    if not secid:
        return base
    s = str(secid)
    if "." in s:
        base["decimal"] = True
        return base
    m = _SECID_TAIL_RE.match(s)
    if not m:
        return base
    digits, letters, year = m.group(2), m.group(3), m.group(4)
    if not digits.isdigit():
        return base
    month, typ = decode_secid_month_type(letters)
    if month is None or typ is None:
        return base
    try:
        strike = float(int(digits))
    except ValueError:
        return base
    base.update({"ok": True, "strike": strike, "type": typ, "month": month,
                 "year_digit": year, "letters": letters})
    return base


def parse_secid_strike_type(secid: str | None) -> tuple[float | None, str | None]:
    """Bulk-decode STRIKE (int digit-run) and OPTIONTYPE (tail 2nd-letter rule).

    Verified 2026-12-04 against the per-SECID description endpoint on 30+
    live + delisted samples (``Si51250BC9`` -> (51250.0, C), ``Si100000BX0`` ->
    (100000.0, P)): the integer digit-run equals the float strike and the tail's
    second letter maps A-L -> call, M-Z -> put (boundary BA..BL=12 call / BM..BX
    =12 put, a clean 12/12 split). Works for both 3-char (``Si...9``) and 4-char
    (``Si...1A``) tails. Decimal-strike codes (any '.', e.g. ``Si84.5CI6``) and
    full-format codes do NOT decode -> (None, None) and fall back to the
    description endpoint (those are a bounded minority).

    Returns ``(strike, type)`` or ``(None, None)`` when undecodable.
    """
    d = decode_secid_full(secid)
    return d["strike"], d["type"]


def resolve_expiry_year(year_digit: str | int,
                        first_seen: date | None,
                        today: date) -> int | None:
    """Smallest expiry year G with ``G % 10 == Y`` under spec §2 constraints.

    ``G >= max(2019, first_seen year)`` and ``G`` must not give an expiry later
    than ``today + 24 months`` (2026 is not confused with 2016). Pure helper
    for the decoder validation path only.
    """
    try:
        y = int(year_digit)
    except (TypeError, ValueError):
        return None
    if not (0 <= y <= 9):
        return None
    lo = max(2019, (first_seen or today).year)
    hi = today.year + 2  # today + ~24 months
    cand = (2000 + 10 * k + y for k in range(10))
    for g in cand:
        if lo <= g <= hi:
            return g
    return None


def listing_identity_rows(rows: list[dict[str, Any]],
                          columns: list[str]) -> list[dict[str, Any]]:
    """Normalize live-listing rows to an identity dict per row (keep raw).

    Pure projection used by both the listing path and the description path.
    """
    col = {c: i for i, c in enumerate(columns)}
    out: list[dict[str, Any]] = []
    for r in rows:
        pick = dict(zip(columns, r))
        out.append({
            "SECID": str(pick.get("SECID") or "").strip(),
            "ASSETCODE": str(pick.get("ASSETCODE") or "").strip(),
            "STRIKE": str_to_float(pick.get("STRIKE")),
            "OPTIONTYPE": str(pick.get("OPTIONTYPE") or "").strip() or None,
            "LASTDELDATE": _fmt_date(pick.get("LASTDELDATE")),
            "FRSTTRADE": _fmt_date(pick.get("FRSTTRADE")),
            "SHORTNAME": str(pick.get("SHORTNAME") or "").strip() or None,
        })
    return out


def _fmt_date(value: Any) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    d = _to_date(value)
    return d.isoformat() if d else None


def _to_date(value: Any) -> date | None:
    import pandas as pd
    try:
        parsed = pd.to_datetime(str(value), errors="coerce")
    except Exception:  # noqa: BLE001
        return None
    if pd.isna(parsed):
        return None
    return parsed.date() if hasattr(parsed, "date") else None


__all__ = [
    "OPTIONS_ASSETCODE", "ASSET_BY_ASSETCODE", "OPTIONS_ASSETS",
    "parse_shortname_expiry", "parse_shortname_type", "str_to_float",
    "decode_secid_tail", "decode_secid_month_type", "decode_secid_full",
    "parse_secid_strike_type", "resolve_expiry_year", "listing_identity_rows",
]
