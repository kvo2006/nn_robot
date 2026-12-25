"""A1 (VER-20261221-005-B4) — байт-сверка свежего канон-отчёта с билдерским.

Канон == детерминированный научный слой: весь report JSON БЕЗ служебных
нedeterminистических полей (generated_utc/elapsed_s/payload_sha256/canon_rerun/
fit_secs/gpu) должен быть байт-идентичен (по построению payload_sha — тот же
сортабельный сериализованный слой). Сравниваем два JSON по этим полям строго.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXCLUDE = ("generated_utc", "elapsed_s", "payload_sha256", "canon_rerun",
           "fit_secs", "gpu")


def payload(rep: dict) -> dict:
    return {k: v for k, v in rep.items() if k not in EXCLUDE}


def norm(o):
    if isinstance(o, dict):
        return {k: norm(v) for k, v in sorted(o.items())}
    if isinstance(o, list):
        return [norm(v) for v in o]
    return o


def main() -> int:
    fresh = Path(sys.argv[1])
    builder = Path(sys.argv[2])
    a = json.loads(fresh.read_text(encoding="utf-8"))
    b = json.loads(builder.read_text(encoding="utf-8"))

    pa, pb = norm(payload(a)), norm(payload(b))
    print(f"compare {fresh.name} (fresh) vs {builder.name} (builder)")
    print(f"canon_rerun(fresh)  = {json.loads(fresh.read_text())['canon_rerun']}")
    print(f"canon_rerun(builder)= {json.loads(builder.read_text())['canon_rerun']}")

    # топ-уровень
    keys_common = sorted(set(pa) & set(pb))
    keys_only_a = sorted(set(pa) - set(pb))
    keys_only_b = sorted(set(pb) - set(pa))
    if keys_only_a or keys_only_b:
        print(f"top-level key diff -> only fresh: {keys_only_a}; only builder: {keys_only_b}")
        return 1

    diffs: list[str] = []
    for k in keys_common:
        if pa[k] != pb[k]:
            # локализуем внутри структуры
            if isinstance(pa[k], dict) and isinstance(pb[k], dict):
                md = sorted(set(pa[k].keys()) & set(pb[k].keys()) | set(pa[k].keys()) | set(pb[k].keys()))
                for mk in md:
                    if pa[k].get(mk) != pb[k].get(mk):
                        diffs.append(f"{k}.{mk}: fresh={json.dumps(pa[k].get(mk), ensure_ascii=False)[:120]} "
                                     f"builder={json.dumps(pb[k].get(mk), ensure_ascii=False)[:120]}")
            else:
                diffs.append(f"{k}: fresh={json.dumps(pa[k], ensure_ascii=False)[:120]} "
                             f"builder={json.dumps(pb[k], ensure_ascii=False)[:120]}")

    if diffs:
        print(f"\n=== DIVERGENT: {len(diffs)} diff(s) ===")
        for d in diffs[:60]:
            print(" -", d)
        return 2

    print("\n=== OK: scientific payload byte-identical (sans nondeterministic fields) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
