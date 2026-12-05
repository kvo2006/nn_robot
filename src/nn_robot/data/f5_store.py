"""F5/v1 feature store (PLAN-20261204 step 2 -> 3, ADR-0023, TRIALS T-04).

``F5 = F4 + O_*``: the frozen F4 store (8 core columns + 160 features, one row
per ``(contract_id, day, side)``, 25 880 rows) plus the 22-column option-surface
block ``O_*`` (aligned on the unique ``(contract_id, day)`` grid, 0 drop, NaN
for missing/illiquid/MMI-PT-PD).

Contract pinned by ``dataset_v5`` (the D5 tail-first TCN adapter): the F5 frame
must carry the F4 core columns (``contract_id, day, side, split, y, r_multiple,
barrier, hazard``) and exactly ``160 + 22 = 182`` feature columns -- i.e. the
F4 store's stored column order plus the 22 ``O_*`` columns appended in the spec
§4 order.  ``split`` is left as-is (the adapter renames ``split -> segment``).

Assembler is pure/deterministic (stable sorts, no RNG); NaN-not-drop: the
``O_*`` columns are NaN for rows outside the option surface, rows are never
dropped and keys are never changed.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from nn_robot.data.features_o import O_FEATURES


def _norm_key(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out = out.rename(columns={c: c for c in out.columns})
    for c in ("contract_id", "day"):
        if c not in out.columns:
            raise ValueError(f"frame missing '{c}' for key normalize")
    out["contract_id"] = out["contract_id"].astype(str)
    out["day"] = pd.DatetimeIndex(
        pd.to_datetime(out["day"], errors="coerce")).normalize()
    return out


def key_set(frame: pd.DataFrame) -> set[tuple[str, np.datetime64]]:
    out = _norm_key(frame[["contract_id", "day"]])
    return set(zip(out["contract_id"], out["day"].to_numpy(dtype="datetime64[ns]")))


def assert_arity(o_keys: set[tuple[str, np.datetime64]],
                 f4_keys: set[tuple[str, np.datetime64]], what: str = "O_*") -> None:
    """Fail unless ``o_keys == unique (contract_id, day) keys of the F4 grid``."""
    right = f4_keys - o_keys
    if right:
        raise ValueError(
            f"{what}: {len(right)} F4 grid keys missing in the block "
            f"(right_only); sample {sorted(right)[:5]}")
    left = o_keys - f4_keys
    if left:
        raise ValueError(
            f"{what}: {len(left)} block keys outside the F4 grid "
            f"(left_only); sample {sorted(left)[:5]}")


def assemble_f5(
    f4: pd.DataFrame,
    o_block: pd.DataFrame,
    *,
    o_features: Sequence[str] = O_FEATURES,
    expected_o: int = 22,
) -> pd.DataFrame:
    """Assemble ``F5 = F4 columns (stored order) + O_* columns (spec order).``

    ``f4`` : the frozen F4 store frame.  ``o_block`` : the O_* block with
    ``(contract_id, day)`` + the 22 O_* columns.  ``o_features`` : the ordered
    O_* column list (default :data:`O_FEATURES`); its length must equal
    ``expected_o`` (fail-fast).  Rows are never dropped and keys are invariant;
    result is sorted by ``(contract_id, day, side)`` (stable mergesort).
    """
    off = list(o_features)
    if len(off) != expected_o:
        raise ValueError(
            f"O_* feature list has {len(off)} columns != expected {expected_o}")
    if len(set(off)) != len(off):
        raise ValueError("O_* feature list must be unique")
    missing_o = [c for c in off if c not in o_block.columns]
    if missing_o:
        raise ValueError(f"O_* block missing columns {missing_o}")

    f4k = _norm_key(f4[["contract_id", "day"]]).drop_duplicates()
    ok_ = _norm_key(o_block[["contract_id", "day"]]).drop_duplicates()
    assert_arity(key_set(o_block), key_set(f4), "O_*")
    if len(ok_) != len(f4k):
        raise ValueError(
            f"O_* unique keys {len(ok_)} != F4 unique keys {len(f4k)} "
            f"(expected the same (contract_id, day) grid)")

    base = f4.copy()
    base["contract_id"] = base["contract_id"].astype(str)
    base["day"] = pd.DatetimeIndex(
        pd.to_datetime(base["day"], errors="coerce")).normalize()

    ocols = o_block[["contract_id", "day"] + off].copy()
    ocols["contract_id"] = ocols["contract_id"].astype(str)
    ocols["day"] = pd.DatetimeIndex(
        pd.to_datetime(ocols["day"], errors="coerce")).normalize()

    merged = base.merge(ocols, on=["contract_id", "day"], how="left",
                        validate="many_to_one")
    if len(merged) != len(base):
        raise ValueError(f"F5 merge changed row count: {len(base)} -> {len(merged)}")
    if int(base[["contract_id", "day"]].duplicated().sum()) != len(base) - len(f4k):
        # every F4 row is one grid row (side axis); the merge must not multiply.
        n_grid = len(f4k)
        if n_grid * 2 != len(base) or len(merged) != len(base):
            raise ValueError("F5 merge orientation unexpected (grid x 2 sides)")
    for c in off:
        merged[c] = pd.to_numeric(merged[c], errors="coerce")

    schema = list(base.columns) + off
    merged = merged[schema]
    assert list(merged.columns) == schema
    return merged.sort_values(["contract_id", "day", "side"], kind="mergesort") \
        .reset_index(drop=True)


__all__ = ["O_FEATURES", "assemble_f5", "assert_arity", "key_set",
           "assemble_f5",]
