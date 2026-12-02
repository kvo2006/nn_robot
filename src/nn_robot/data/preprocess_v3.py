"""A6 NN preprocessing (PLAN-20261202 section 3 A6, section 8 P2).

Pure-fit, byte-deterministic transformation for the neural pipeline (D2/D3):
- **winsor** by *train* quantiles (``winsor_low_pct``/``winsor_high_pct``,
  default 0.1 / 99.9) -- clamps any value to the train range;
- **rank-gauss**: maps each value to the train empirical CDF percentile and
  then to ``N(0,1)`` via the inverse normal CDF (``np.interp`` on the sorted
  train values, clipped to ``[eps, 1-eps]``);
- **NaN mask as a separate input**: for every feature an extra ``<c>_na``
  boolean column (1.0 = missing); the gauss value for missing cells is filled
  with ``na_fill`` (default 0.0 = neutral);
- **cluster embeddings instead of one-hot**: a categorical column is mapped to
  an integer ``cluster_id`` (index into an embedding table the model owns);
  unseen categories go to a deterministic out-of-vocabulary bucket.

``PP3Params``/``PP3Preprocessor`` are self-contained (fit on train, save the
params to an artifact, load and apply to val/test); val/test never influence
the fitted parameters. The transform is *per-cell*, so permuting rows of a day
does not change any cell value (within-day order invariance), and it is
byte-deterministic (identical input -> identical bytes).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PREPROCESS_V3_YAML = PROJECT_ROOT / "configs" / "preprocess_v3.yaml"

# Transform output columns, one pair per numeric feature + cluster column.
PP3_NUMERIC_PREFIX = "__rg"
PP3_NA_SUFFIX = "__na"
PP3_CLUSTER_COL = "cluster_id"
# Params artifact key used by save_params/load_params.
PARAMS_ARTIFACT_NAME = "params.npz"


class PP3Config(BaseModel):
    """Preprocess config (``configs/preprocess_v3.yaml``). Defaults mirror
    the committed config so a bare :class:`PP3Config` is a valid test config.
    """

    feature_set: str = "F3"
    version: str = "PP3/v1"
    block: str = "PP3"
    winsor_low_pct: float = Field(default=0.1, ge=0.0, lt=50.0)
    winsor_high_pct: float = Field(default=99.9, gt=50.0, le=100.0)
    rank_gauss_eps: float = Field(default=1e-6, gt=0.0, lt=0.5)
    na_fill: float = Field(default=0.0, ge=-1.0, le=1.0)
    # CLI-only
    features_dir: str = ""
    train_parquet: str = ""
    out_root: str = "data/processed/preprocess_v3"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "PP3Config":
        """Load the ``preprocess_v3`` section of configs/preprocess_v3.yaml."""
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_PREPROCESS_V3_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "preprocess_v3" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'preprocess_v3' key")
        return cls.model_validate(raw["preprocess_v3"])


@dataclass(frozen=True)
class PP3Params:
    """Fitted per-feature transformation state (train-only, serialisable).

    ``x_sorted``/``p`` are the rank-gauss lookup tables (sorted unique train
    values and their ``(i+0.5)/n`` percentiles); ``winsor_low``/``winsor_high``
    are the train quantile clamps. ``cluster_cats`` is the deterministic
    category->index mapping (sorted unique train values).
    """

    feature_cols: list[str]
    cluster_col: str | None
    x_sorted: dict[str, np.ndarray] = field(default_factory=dict)
    p: dict[str, np.ndarray] = field(default_factory=dict)
    winsor_low: dict[str, float] = field(default_factory=dict)
    winsor_high: dict[str, float] = field(default_factory=dict)
    cluster_cats: list[str] | None = None
    eps: float = 1e-6
    na_fill: float = 0.0

    @property
    def n_clusters(self) -> int:
        if self.cluster_col is None:
            return 0
        return (len(self.cluster_cats) if self.cluster_cats else 0) + 1  # + OOV

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "feature_cols": list(self.feature_cols),
            "cluster_col": self.cluster_col,
            "winsor_low": self.winsor_low,
            "winsor_high": self.winsor_high,
            "cluster_cats": self.cluster_cats,
            "eps": self.eps,
            "na_fill": self.na_fill,
            "_kind": "PP3Params/v1",
        }

    def save(self, path: Path | str) -> Path:
        """Write the params as deterministic ``.npz`` + sidecar ``.json``.

        Arrays are stored with ``allow_pickle=False``; the JSON sidecar carries
        the scalars/metadata. Returns the npz path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        for idx, feat in enumerate(self.feature_cols):
            arrays[f"x_{idx}"] = np.asarray(self.x_sorted[feat])
            arrays[f"p_{idx}"] = np.asarray(self.p[feat])
        np.savez(path, allow_pickle=False, **arrays)
        path.with_suffix(".json").write_text(
            json.dumps(self.to_json_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: Path | str) -> "PP3Params":
        """Reload params written by :meth:`save` (both files must be present)."""
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta.get("_kind") != "PP3Params/v1":
            raise ValueError(f"{path}: not a PP3Params artifact")
        z = np.load(path, allow_pickle=False)
        feature_cols = list(meta["feature_cols"])
        x_sorted = {c: z[f"x_{i}"] for i, c in enumerate(feature_cols)}
        p = {c: z[f"p_{i}"] for i, c in enumerate(feature_cols)}
        return cls(
            feature_cols=feature_cols,
            cluster_col=meta.get("cluster_col"),
            x_sorted=x_sorted,
            p=p,
            winsor_low=dict(meta["winsor_low"]),
            winsor_high=dict(meta["winsor_high"]),
            cluster_cats=meta.get("cluster_cats"),
            eps=float(meta["eps"]),
            na_fill=float(meta["na_fill"]),
        )


def _rank_gauss_1d(
    values: np.ndarray,
    x_sorted: np.ndarray,
    p: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Winsor-then-rank-gauss for one feature (pure, per-cell).

    ``values`` may contain NaN (masked by the caller afterwards); finite cells
    are clipped to ``[x_sorted[0], x_sorted[-1]]`` (== train winsor range) and
    mapped through the ECDF, so no value can leave ``[eps, 1-eps]``.
    """
    v = np.asarray(values, dtype=float).copy()
    nan = ~np.isfinite(v)
    v = np.clip(v, x_sorted[0], x_sorted[-1])
    u = np.interp(v, x_sorted, p)
    u = np.clip(u, eps, 1.0 - eps)
    out = stats.norm.ppf(u)
    out[nan] = np.nan
    return out


class PP3Preprocessor:
    """Fit-on-train / apply-anywhere transformation with stored params."""

    def __init__(self, cfg: PP3Config | None = None) -> None:
        self.cfg = cfg if cfg is not None else PP3Config()
        self.params: PP3Params | None = None

    # -- fitting -------------------------------------------------------------

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        feature_cols: Sequence[str],
        cluster_col: str | None = None,
    ) -> "PP3Preprocessor":
        """Fit all per-feature params from ``train_df`` (train-only).

        Pure/stateless w.r.t. row order: percentile computations are
        order-independent, so re-fitting on a permuted train frame yields the
        same params. ``feature_cols`` must all exist; ``cluster_col`` optional.
        """
        if not isinstance(train_df, pd.DataFrame):
            raise TypeError("train_df must be a pandas DataFrame")
        missing = [c for c in feature_cols if c not in train_df.columns]
        if missing:
            raise ValueError(f"feature_cols not in train_df: {missing}")
        if cluster_col is not None and cluster_col not in train_df.columns:
            raise ValueError(f"cluster_col not in train_df: {cluster_col}")
        low, high = self.cfg.winsor_low_pct, self.cfg.winsor_high_pct
        x_sorted: dict[str, np.ndarray] = {}
        p: dict[str, np.ndarray] = {}
        w_low: dict[str, float] = {}
        w_high: dict[str, float] = {}
        eps = self.cfg.rank_gauss_eps
        for feat in feature_cols:
            col = pd.to_numeric(train_df[feat], errors="coerce").to_numpy(dtype=float)
            vals = col[np.isfinite(col)]
            if len(vals) == 0:
                raise ValueError(f"fit: feature {feat!r} has no finite train values")
            ql, qh = np.percentile(vals, [low, high])
            w_low[feat], w_high[feat] = float(ql), float(qh)
            # deterministic lookup over the *winsored* train values
            xs = np.unique(np.clip(vals, ql, qh))
            xs.sort()
            x_sorted[feat] = xs
            p[feat] = (np.arange(len(xs), dtype=float) + 0.5) / len(xs)
        cluster_cats = None
        if cluster_col is not None:
            cluster_cats = sorted(str(c) for c in train_df[cluster_col].dropna().unique())
        self.params = PP3Params(
            feature_cols=list(feature_cols),
            cluster_col=cluster_col,
            x_sorted=x_sorted,
            p=p,
            winsor_low=w_low,
            winsor_high=w_high,
            cluster_cats=cluster_cats,
            eps=eps,
            na_fill=self.cfg.na_fill,
        )
        return self

    # -- apply ---------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted transform to ``df`` (pure, per-cell).

        Returns a frame with columns ``<c>__rg`` and ``<c>__na`` per numeric
        feature plus ``cluster_id`` (when a cluster column was fitted). NaN
        cells get ``na_fill`` as gauss value and ``1.0`` in the mask. Row
        permutation never changes any cell value.
        """
        if self.params is None:
            raise RuntimeError("transform() before fit()")
        prm = self.params
        missing = [c for c in prm.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"transform: missing feature cols: {missing}")
        out: dict[str, Any] = {}
        for feat in prm.feature_cols:
            col = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=float)
            g = _rank_gauss_1d(col, prm.x_sorted[feat], prm.p[feat], prm.eps)
            nan = ~np.isfinite(g)
            g[nan] = prm.na_fill
            out[f"{feat}{PP3_NUMERIC_PREFIX}"] = g
            out[f"{feat}{PP3_NA_SUFFIX}"] = nan.astype(np.float64)
        if prm.cluster_col is not None:
            cats = prm.cluster_cats or []
            lookup = {c: i for i, c in enumerate(cats)}
            raw = df[prm.cluster_col].astype(str)
            out[PP3_CLUSTER_COL] = np.asarray(
                [lookup.get(c, len(cats)) for c in raw], dtype=np.int64,
            )
        cols: list[str] = []
        for feat in prm.feature_cols:
            cols += [f"{feat}{PP3_NUMERIC_PREFIX}", f"{feat}{PP3_NA_SUFFIX}"]
        if prm.cluster_col is not None:
            cols.append(PP3_CLUSTER_COL)
        return pd.DataFrame(out, columns=cols)


__all__ = [
    "PP3Config", "PP3Params", "PP3Preprocessor",
    "PP3_NUMERIC_PREFIX", "PP3_NA_SUFFIX", "PP3_CLUSTER_COL",
    "PARAMS_ARTIFACT_NAME", "DEFAULT_PREPROCESS_V3_YAML",
]
