# -*- coding: utf-8 -*-
"""
903b_rebuild_ml_bootstrap.py
============================

Build ``data/processed/ML_bootstrap_ci_results.csv``, the out-of-fold bootstrap
table behind SI Table S15.

What is computed
----------------
1. Out-of-fold (OOF) predictions of RF and XGB from the canonical 5-fold split
   in ``data_split.json`` (the same folds as 301), on the training pool.
   One repeat; models come from ``utils_benchmark.get_tree_model``; features are
   standardised inside each fold.
2. A 95 % percentile bootstrap (resampling pooled OOF rows) for R2, RMSE and
   MAE (yield in FRACTION units) on these splits:
       overall | cat_<catalyst_system_type> | yield_low/mid/high
   Row layout: model, split, metric, point, ci_95_lo, ci_95_hi
   Splits with fewer than MIN_N rows are written with NaN CI and are skipped
   for R2 when the subset has zero variance.

Feature set
-----------
``xtb_cond_inter`` (the default) uses the xTB, reaction-condition and
interaction columns, with no DRFP block and no learned encoder, so the OOF
predictions carry no target leakage from the PCL-AE that 301 fits on all rows
before CV.  ``--feature-set drfp_xtb_cond_inter`` appends the raw DRFP bits.
The condition columns are resolved by ``require_cond_cols`` (7-D).

The seed is fixed (``SEED = 2026``), so re-running this script reproduces the
committed table to floating-point precision.

Usage
-----
    python src/analysis/diagnostics/903b_rebuild_ml_bootstrap.py
    python src/analysis/diagnostics/903b_rebuild_ml_bootstrap.py --n-boot 2000 --out tmp.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = os.environ.get("CO2_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from data_split import kfold_folds, load_manifest  # noqa: E402
from utils_benchmark import get_tree_model, load_best_variant_from_meta, load_data  # noqa: E402

DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "processed", "ML_bootstrap_ci_results.csv")
MODELS = ["RF", "XGB"]
SEED = 2026
MIN_N = 5
YIELD_BINS = [  # labels kept identical to the previous file (en dash)
    ("yield_low (0\u201340%)", 0.0, 0.40),
    ("yield_mid (40\u201370%)", 0.40, 0.70),
    ("yield_high (70\u2013100%)", 0.70, 1.0000001),
]


def oof_predictions(model_name: str, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pooled OOF predictions over the canonical 5 folds (each row predicted once)."""
    pred = np.full(len(y), np.nan)
    for _fold_id, tr, te in kfold_folds(load_manifest()):
        scaler = StandardScaler()
        model = get_tree_model(model_name)
        model.fit(scaler.fit_transform(X[tr]), y[tr])
        pred[te] = np.clip(model.predict(scaler.transform(X[te])), 0.0, 1.0)
    if np.isnan(pred).any():
        raise RuntimeError("some rows were not covered by the 5-fold manifest")
    return pred


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "R2": float(r2_score(y, p)) if len(y) > 1 and np.ptp(y) > 0 else float("nan"),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": float(mean_absolute_error(y, p)),
    }


def bootstrap_rows(model: str, split: str, y: np.ndarray, p: np.ndarray,
                   n_boot: int, rng: np.random.Generator) -> list[dict]:
    point = _metrics(y, p)
    n = len(y)
    if n < MIN_N:
        return [{"model": model, "split": split, "metric": m, "point": v,
                 "ci_95_lo": float("nan"), "ci_95_hi": float("nan")} for m, v in point.items()]
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = {m: np.empty(n_boot) for m in point}
    for b in range(n_boot):
        mb = _metrics(y[idx[b]], p[idx[b]])
        for m in point:
            boots[m][b] = mb[m]
    rows = []
    for m, v in point.items():
        lo, hi = np.nanpercentile(boots[m], [2.5, 97.5]) if np.isfinite(boots[m]).any() \
            else (float("nan"), float("nan"))
        rows.append({"model": model, "split": split, "metric": m, "point": v,
                     "ci_95_lo": float(lo), "ci_95_hi": float(hi)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feature-set", choices=["xtb_cond_inter", "drfp_xtb_cond_inter"],
                    default="xtb_cond_inter")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true",
                    help="accepted for pipeline compatibility; the output is always overwritten")
    args = ap.parse_args()

    try:
        variant = load_best_variant_from_meta()[0]
    except Exception as e:  # ablation meta not available -> canonical default
        print(f"[903b] best-variant meta unavailable ({e}); using 'full'")
        variant = "full"
    X_drfp, X_xtb, X_cond, _X_cat, X_inter, y, df, _g, _xc, _dv = load_data(variant)
    y = y.astype(float)
    X = np.hstack([X_xtb, X_cond, X_inter]).astype(np.float32)
    if args.feature_set == "drfp_xtb_cond_inter":
        X = np.hstack([X_drfp, X]).astype(np.float32)
    print(f"[903b] n={len(y)} rows, feature set={args.feature_set}, X={X.shape}")

    cat = df["catalyst_system_type"].fillna("unknown").astype(str).to_numpy()
    rng = np.random.default_rng(SEED)
    rows: list[dict] = []
    for model in MODELS:
        p = oof_predictions(model, X, y)
        print(f"  {model}: OOF R2={r2_score(y, p):.4f}")
        rows += bootstrap_rows(model, "overall", y, p, args.n_boot, rng)
        for c in sorted(set(cat)):
            m = cat == c
            rows += bootstrap_rows(model, f"cat_{c}", y[m], p[m], args.n_boot, rng)
        for label, lo, hi in YIELD_BINS:
            m = (y >= lo) & (y < hi)
            rows += bootstrap_rows(model, label, y[m], p[m], args.n_boot, rng)

    out = pd.DataFrame(rows, columns=["model", "split", "metric", "point", "ci_95_lo", "ci_95_hi"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[903b] wrote {len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
