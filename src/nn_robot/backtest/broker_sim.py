"""Portfolio book keeping: one contract, one cluster, concurrency limits.

Spec: ``docs/architecture/backtest-engine.md`` section 5 (event loop and
portfolio constraints). This is the *broker* layer of the engine: it answers
"may this candidate open given the currently open book?" efficiently and
without I/O, purely from candidate/position windows.

A position occupies the half-open-ish window ``[t0, t1)`` and conflicts with a
candidate when the two windows overlap::

    candidate_t0 < open.t1 and open.t0 < candidate_t1

Conflicts are returned as a list of reasons in priority order (spec section 5,
steps 1-3):

1. ``position_on_contract`` -- a position on the same ``secid`` is open;
2. ``cluster_occupied``      -- a position in the same ``cluster`` is open
   (``one_per_cluster``);
3. ``max_concurrent``        -- the count of overlapping open positions already
   reaches ``max_concurrent``.

``block_reasons`` counts only *overlapping* positions, so it stays correct
even for a book that has not been purged yet; ``purge_closed`` optionally
drops positions whose ``t1`` has passed to keep the book lean and to mirror
the spec's explicit closing semantics. No RNG, no I/O -- deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

__all__ = [
    "OpenPosition",
    "OpenBook",
    "block_reasons",
    "add_position",
    "purge_closed",
    "REASON_POSITION_ON_CONTRACT",
    "REASON_CLUSTER_OCCUPIED",
    "REASON_MAX_CONCURRENT",
]

# Canonical skip reasons (shared with the engine).
REASON_POSITION_ON_CONTRACT = "position_on_contract"
REASON_CLUSTER_OCCUPIED = "cluster_occupied"
REASON_MAX_CONCURRENT = "max_concurrent"


@dataclass(frozen=True)
class OpenPosition:
    """One open position; ``contracts`` contracts live in ``[t0, t1)``."""

    secid: str
    cluster: str
    t0: datetime
    t1: datetime
    contracts: int


@dataclass
class OpenBook:
    """Mutable collection of currently open positions (appended in event order)."""

    positions: list[OpenPosition] = field(default_factory=list)


def _overlaps(
    cand_t0: datetime, cand_t1: datetime, pos_t0: datetime, pos_t1: datetime
) -> bool:
    """Windows overlap when ``cand_t0 < pos_t1`` and ``pos_t0 < cand_t1``.

    ``t1`` is the closing/decision time; a position whose ``t1`` equals the
    candidate's ``t0`` is already closed (no overlap).
    """
    return cand_t0 < pos_t1 and pos_t0 < cand_t1


def block_reasons(
    candidate_t0: datetime,
    candidate_t1: datetime,
    secid: str,
    cluster: str,
    book: OpenBook,
    max_concurrent: int,
    one_per_cluster: bool = True,
    one_per_contract: bool = True,
) -> list[str]:
    """Reasons why ``candidate`` cannot open; empty list means it can.

    Only *overlapping* positions are considered, so the function is correct
    whether or not ``purge_closed`` was called first. Reasons come in spec
    priority order: position_on_contract, cluster_occupied, max_concurrent.
    ``one_per_contract`` gates the position_on_contract check (== the engine
    config flag, spec section 5 step 1); ``one_per_cluster`` the cluster one.
    """
    if not isinstance(book, OpenBook):
        raise TypeError(f"book must be an OpenBook, got {book!r}")
    if not isinstance(max_concurrent, int) or isinstance(max_concurrent, bool):
        raise TypeError(f"max_concurrent must be an int, got {max_concurrent!r}")
    if max_concurrent < 1:
        raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
    overlapping = [
        p
        for p in book.positions
        if _overlaps(candidate_t0, candidate_t1, p.t0, p.t1)
    ]
    reasons: list[str] = []
    if one_per_contract and any(p.secid == secid for p in overlapping):
        reasons.append(REASON_POSITION_ON_CONTRACT)
    if one_per_cluster and any(p.cluster == cluster for p in overlapping):
        reasons.append(REASON_CLUSTER_OCCUPIED)
    if len(overlapping) >= max_concurrent:
        reasons.append(REASON_MAX_CONCURRENT)
    return reasons


def add_position(
    book: OpenBook,
    secid: str,
    cluster: str,
    t0: datetime,
    t1: datetime,
    contracts: int,
) -> None:
    """Open a position in ``book`` (guard: window must be positive in time)."""
    if not isinstance(book, OpenBook):
        raise TypeError(f"book must be an OpenBook, got {book!r}")
    if not (isinstance(t0, datetime) and isinstance(t1, datetime)):
        raise TypeError("t0/t1 must be datetime-like (pandas Timestamp ok)")
    if t1 <= t0:
        raise ValueError(f"t1 must be after t0, got t0={t0!r}, t1={t1!r}")
    book.positions.append(
        OpenPosition(
            secid=secid,
            cluster=cluster,
            t0=t0,
            t1=t1,
            contracts=_require_contracts(contracts),
        )
    )


def purge_closed(book: OpenBook, until_t0: datetime) -> None:
    """Drop every position whose window ends at or before ``until_t0``."""
    if not isinstance(book, OpenBook):
        raise TypeError(f"book must be an OpenBook, got {book!r}")
    book.positions[:] = [p for p in book.positions if p.t1 > until_t0]


def _require_contracts(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"contracts must be an int, got {value!r}")
    if value < 1:
        raise ValueError(f"contracts must be >= 1, got {value}")
    return value
