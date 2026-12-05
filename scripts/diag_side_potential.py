"""Pre-check W2 (PLAN-20261206): содержательность «стороны» как таргета.

Read-only: test (day > 2025-09-26) НЕ читается. Всё считается на train+val frozen-меток
1.0/1.65/H30. Печатает:

1. совместное распределение сторон (both-win / neither-win / oracle-side потолок);
2. декомпозицию d_y = y_long - y_short (доля дисперсии «на уровне дня» vs «внутри дня»);
3. требуемую точность выбора стороны (L = 2.0 * accuracy в случае «есть победитель»);
4. честный OOS-тест простейшего правила: сторона на актив, выбранная на train, на val.
"""
from __future__ import annotations

import pyarrow.dataset as ds
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LONG = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W02lab-1" / "long"
SHORT = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W03lab-short" / "short"
FRONT = ROOT / "data" / "reference" / "front_v2" / "RUN-20261201-062645-b199927" / "front_calendar.parquet"
TRAIN_END = "2024-07-26"
VAL_END = "2025-09-26"  # дальше — test, НЕ читаем


def load_labels(path: Path) -> "object":
    dset = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    frame = dset.to_table(columns=["contract_id", "day", "y", "r_multiple"]).to_pandas()
    frame["day"] = frame["day"].astype(str).str[:10]
    return frame[frame["day"] <= VAL_END]


def main() -> int:
    long_df = load_labels(LONG).rename(columns={"y": "y_long", "r_multiple": "r_long"})
    short_df = load_labels(SHORT).rename(columns={"y": "y_short", "r_multiple": "r_short"})
    m = long_df.merge(short_df, on=["contract_id", "day"], how="inner")
    front = ds.dataset(FRONT, format="parquet").to_table(columns=["secid", "asset"]).to_pandas()
    amap = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    m["asset"] = m["contract_id"].map(amap)
    m["year"] = m["day"].str[:4]
    m["seg"] = m["day"].map(lambda d: "train" if d <= TRAIN_END else "val")
    print(f"pairs={len(m)}  assets={m['asset'].nunique()}  days={m['day'].nunique()}  "
          f"nan_asset={int(m['asset'].isna().sum())}")

    both = float(((m.y_long == 1) & (m.y_short == 1)).mean())
    neither = float(((m.y_long == 0) & (m.y_short == 0)).mean())
    either = 1.0 - neither
    print(f"\n[1] both-win={both:.4f}  neither-win={neither:.4f}  at-least-one={either:.4f}")
    print(f"    y_long={m.y_long.mean():.4f}  y_short={m.y_short.mean():.4f}  "
          f"pooled={(m.y_long.mean() + m.y_short.mean()) / 2:.4f}")
    print(f"    oracle-side base={either:.4f} → потолок лифта vs pooled = "
          f"{either / ((m.y_long.mean() + m.y_short.mean()) / 2):.3f}x")

    d = m.y_long - m.y_short
    day_mean = d.groupby(m["day"]).transform("mean")
    between = float(((day_mean - d.mean()) ** 2).mean())
    total = float(((d - d.mean()) ** 2).mean())
    print(f"\n[2] d_y: mean={d.mean():+.4f}  sd={total ** 0.5:.3f}  "
          f"доля дисперсии на уровне дня={between / total:.3f} (остальное — внутри дня)")

    print("\n[3] требуемая точность стороны (при oracle-потолке):")
    pooled = (m.y_long.mean() + m.y_short.mean()) / 2
    for need in (1.20, 1.30, 1.45, 1.60):
        acc = need * pooled / either
        print(f"    L={need:.2f}x → нужна точность выбора победившей стороны {acc:.3f}")

    print("\n[4] OOS-тест простейшего правила (сторона на актив, выбрана на train):")
    train = m[m.seg == "train"]
    val = m[m.seg == "val"]
    rates = train.groupby("asset")[["y_long", "y_short"]].mean()
    pick = {a: ("long" if r.y_long >= r.y_short else "short") for a, r in rates.iterrows()}
    val_pooled = (val.y_long.mean() + val.y_short.mean()) / 2
    val_sel = val.apply(lambda r: r.y_long if pick.get(r.asset, "long") == "long" else r.y_short, axis=1)
    print(f"    val pooled={val_pooled:.4f}  always_long={val.y_long.mean():.4f}  "
          f"always_short={val.y_short.mean():.4f}  static_per_asset={val_sel.mean():.4f}")
    print(f"    lift static_per_asset = {val_sel.mean() / val_pooled:.3f}x "
          f"(нужно ≥1.15x для W2-гейта)")
    print("    asset: base_sel / pooled / n  (val)")
    for a, g in val.groupby("asset"):
        side = pick.get(a, "long")
        b = float(g.y_long.mean() if side == "long" else g.y_short.mean())
        p = float((g.y_long.mean() + g.y_short.mean()) / 2)
        print(f"      {a:4s} {b:.3f} / {p:.3f} / {len(g):4d}  lift={b / p:.3f}")

    print("\n[6] expanding-window PIT-правило (сторона по всем прошлым годам):")
    years = sorted(m["year"].unique())
    sel_rows, pooled_rows, per_year = [], [], []
    for yr in years[1:]:
        prior = m[m.year < yr]
        if prior.empty:
            continue
        cur = m[m.year == yr]
        pr = prior.groupby("asset")[["y_long", "y_short"]].mean()
        picks = {a: ("long" if r.y_long >= r.y_short else "short") for a, r in pr.iterrows()}
        got = cur.apply(lambda r: r.y_long if picks.get(r.asset, "long") == "long" else r.y_short, axis=1)
        pool = (cur.y_long.mean() + cur.y_short.mean()) / 2
        sel_rows.append(float(got.mean()) * len(got))
        pooled_rows.append(float(pool) * len(got))
        per_year.append((yr, float(got.mean()), float(pool), float(got.mean() / pool), len(got)))
    for yr, b, p, lift, n in per_year:
        print(f"    {yr}: selected={b:.3f} pooled={p:.3f} lift={lift:.3f} n={n}")
    tot_b, tot_p = sum(sel_rows), sum(pooled_rows)
    print(f"    pooled lift (expanding, {sum(x[4] for x in per_year)} rows) = {tot_b / tot_p:.3f}x")

    print("\n[5] стороны по годам (проверка разворота):")
    for y, g in m.groupby("year"):
        print(f"    {y}: long={g.y_long.mean():.3f} short={g.y_short.mean():.3f} "
              f"either={(1 - ((g.y_long == 0) & (g.y_short == 0)).mean()):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
