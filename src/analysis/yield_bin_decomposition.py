# -*- coding: utf-8 -*-
"""Per-yield-bin decomposition (SI Table S15).

Assembles the three blocks of Table S15 from two archived files:

* ``data/processed/ML_bootstrap_ci_results.csv`` — 95 % percentile bootstrap of
  the pooled out-of-fold predictions of the XGBoost and Random Forest models,
  stratified by observed yield bin.  Written by
  ``src/analysis/diagnostics/903b_rebuild_ml_bootstrap.py``.
* ``results_step7_improved_loso/loso_predictions.csv`` — per-reaction LOSO
  predictions of the hybrid diagnostic model (main-text Fig. 4), one
  deterministic run with no bootstrap interval.

Yields are fractions (0-1) in the first file and percentages in the second; the
hybrid block is divided by 100 so that all three pipelines are reported on the
same scale, as in the SI.

Output
------
``results/results_si/table_s15_yield_bins.csv``

Run from the repository root:

    python src/analysis/yield_bin_decomposition.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.environ.get(
    "CO2_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")),
)

BOOTSTRAP_CSV = os.path.join(PROJECT_ROOT, "data", "processed", "ML_bootstrap_ci_results.csv")
LOSO_CSV = os.path.join(PROJECT_ROOT, "results_step7_improved_loso", "loso_predictions.csv")
OUT_CSV = os.path.join(PROJECT_ROOT, "results", "results_si", "table_s15_yield_bins.csv")

# half-open bins on the observed yield (fraction units)
BINS = [
    ("yield_low", 0.0, 0.40),
    ("yield_mid", 0.40, 0.70),
    ("yield_high", 0.70, 1.0000001),
]
MODEL_NAMES = {"XGB": "XGBoost", "RF": "Random Forest"}
COLS = ["model", "yield_bin", "r2", "r2_lo", "r2_hi",
        "rmse", "rmse_lo", "rmse_hi", "mae", "mae_lo", "mae_hi"]


def bootstrap_block() -> list[dict]:
    """XGB / RF rows, read straight out of the archived bootstrap table."""
    df = pd.read_csv(BOOTSTRAP_CSV)
    df = df[df["split"].str.startswith("yield_")].copy()
    df["yield_bin"] = df["split"].str.split(" ").str[0]
    rows = []
    for (model, bin_label), grp in df.groupby(["model", "yield_bin"], sort=False):
        rec = {"model": MODEL_NAMES.get(model, model), "yield_bin": bin_label}
        for metric in ("R2", "RMSE", "MAE"):
            m = grp[grp["metric"] == metric]
            if m.empty:
                continue
            key = metric.lower()
            rec[key] = float(m["point"].iloc[0])
            rec[f"{key}_lo"] = float(m["ci_95_lo"].iloc[0])
            rec[f"{key}_hi"] = float(m["ci_95_hi"].iloc[0])
        rows.append(rec)
    return rows


def hybrid_block() -> list[dict]:
    """Hybrid diagnostic model, recomputed from its per-reaction predictions."""
    pred = pd.read_csv(LOSO_CSV)
    y = pred["actual"].to_numpy(float) / 100.0
    p = pred["predicted"].to_numpy(float) / 100.0
    rows = []
    for label, lo, hi in BINS:
        m = (y >= lo) & (y < hi)
        yb, pb = y[m], p[m]
        ss_res = float(np.sum((yb - pb) ** 2))
        ss_tot = float(np.sum((yb - yb.mean()) ** 2))
        rows.append({
            "model": "Hybrid diagnostic",
            "yield_bin": label,
            "r2": 1.0 - ss_res / ss_tot,
            "rmse": float(np.sqrt(np.mean((yb - pb) ** 2))),
            "mae": float(np.mean(np.abs(yb - pb))),
        })
    return rows


def main() -> None:
    table = pd.DataFrame(bootstrap_block() + hybrid_block())
    for c in COLS:
        if c not in table.columns:
            table[c] = np.nan
    order = {"XGBoost": 0, "Random Forest": 1, "Hybrid diagnostic": 2}
    table["_o"] = table["model"].map(order)
    table["_b"] = table["yield_bin"].map({b[0]: i for i, b in enumerate(BINS)})
    table = table.sort_values(["_o", "_b"])[COLS].reset_index(drop=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    table.to_csv(OUT_CSV, index=False, float_format="%.6f")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {len(table)} rows -> {OUT_CSV}")

    # self-check against the values printed in Table S15
    expected = {
        ("XGBoost", "yield_low"): (-18.062, 0.4195),
        ("XGBoost", "yield_high"): (-3.013, 0.0876),
        ("Random Forest", "yield_low"): (-15.217, 0.3995),
        ("Hybrid diagnostic", "yield_low"): (-42.55, 0.664),
        ("Hybrid diagnostic", "yield_high"): (-0.634, 0.074),
    }
    for (model, b), (r2, mae) in expected.items():
        row = table[(table["model"] == model) & (table["yield_bin"] == b)].iloc[0]
        assert abs(row["r2"] - r2) < 5e-3, (model, b, row["r2"], r2)
        assert abs(row["mae"] - mae) < 5e-4, (model, b, row["mae"], mae)
    print("self-check against Table S15: passed")


if __name__ == "__main__":
    main()
