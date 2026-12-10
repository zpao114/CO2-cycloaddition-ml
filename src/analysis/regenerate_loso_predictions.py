"""Regenerate loso_predictions.csv from 705_improved_loso.py outputs.

Background
----------
`results_step7_improved_loso/loso_predictions.csv` is consumed by
`generate_paper_figures_en.py` (Fig 1, Fig 3, Fig 4).  It must contain one row
per (substrate, row) pair with columns:

    substrate, mechanism, actual, predicted, error

The legacy CSV was produced by a stale "mechanism-prior baseline" that
broadcast a single number per (substrate, mechanism) cell, so the
`predicted` column was effectively constant per group.  That broke Fig 1c,
Fig 3, and Fig 4 because the error distribution became a few delta spikes
rather than a continuous spread.

This script rebuilds the CSV from the *hybrid* predictions emitted by
`705_improved_loso.py` (XGBoost + nearest-neighbour + mechanism-aware prior)
and stored in `improved_loso_results.json` under `per_substrate[*].y_true`
and `per_substrate[*].hybrid_pred`.  The mechanism label is recovered from
`co2_drfp_xtb_extended.csv::catalyst_system_type` (which is what
`generate_paper_figures_en.py` uses for the heatmap/legend).

The 705 pipeline iterates substrates in sorted order; for each held-out
substrate, `y_te = y[test_mask]` follows the row order of the filtered
dataframe (`extraction_status == "valid"`, yield > 0).  We reproduce that
exact ordering so we can zip `(substrate, mechanism, actual)` rows against
the cached `hybrid_pred` lists.

Usage
-----
    python src/analysis/regenerate_loso_predictions.py [--rerun-705] [--out PATH]

Without --rerun-705 the cached `improved_loso_results.json` is reused.  With
--rerun-705 the script first invokes 705_improved_loso.main() to refresh the
JSON (≈ 3–5 min on this project).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = os.environ.get("CO2_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
DATA_CSV = os.path.join(PROJECT_ROOT, "results", "results_cho_diagnostic",
                          "co2_drfp_xtb_extended.csv")
JSON_RESULTS = os.path.join(PROJECT_ROOT, "results_step7_improved_loso",
                             "improved_loso_results.json")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "results_step7_improved_loso",
                            "loso_predictions.csv")

# Make 705 importable when --rerun-705 is requested
LOSO_DIR = os.path.join(PROJECT_ROOT, "src", "analysis", "loso")


# --------------------------------------------------------------------------
# Filter helper – must mirror 705_improved_loso.load_data() row ordering
# --------------------------------------------------------------------------
def load_filtered_dataframe(data_csv: str) -> pd.DataFrame:
    """Return the dataframe after the same filters applied by 705."""
    df = pd.read_csv(data_csv, encoding="utf-8-sig")
    df = df[df["extraction_status"] == "valid"].copy()
    df = df.dropna(subset=["yield (%)"])
    df = df[df["yield (%)"] > 0].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------
# Optional: rerun 705 if cached JSON is missing or stale
# --------------------------------------------------------------------------
def rerun_705_if_requested(force: bool) -> None:
    """Re-run 705_improved_loso.main() to refresh the JSON."""
    if not force and os.path.exists(JSON_RESULTS):
        return
    if not os.path.isdir(LOSO_DIR):
        raise FileNotFoundError(f"Cannot find 705 script at {LOSO_DIR}")
    sys.path.insert(0, LOSO_DIR)
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
    import importlib
    script_705 = importlib.import_module("705_improved_loso")
    print("[regenerate] Re-running 705_improved_loso.main() …")
    script_705.main()
    print("[regenerate] 705 finished, JSON refreshed.")


# --------------------------------------------------------------------------
# Main rebuild
# --------------------------------------------------------------------------
def build_predictions_df(df: pd.DataFrame, json_path: str) -> pd.DataFrame:
    """Rebuild a per-row LOSO prediction dataframe from the JSON cache."""
    with open(json_path, "r", encoding="utf-8") as fh:
        results = json.load(fh)

    per_sub = {ps["substrate"]: ps for ps in results["per_substrate"]}

    rows = []
    for substrate in sorted(per_sub.keys()):
        ps = per_sub[substrate]
        sub_df = df[df["reactant_name"] == substrate].reset_index(drop=True)
        if len(sub_df) != ps["n_test"]:
            raise RuntimeError(
                f"Row-count mismatch for {substrate!r}: filtered df has "
                f"{len(sub_df)} rows but JSON reports n_test={ps['n_test']}. "
                "Was the dataset changed since 705 last ran?"
            )
        if len(sub_df) != len(ps["y_true"]):
            raise RuntimeError(
                f"y_true length mismatch for {substrate!r}: "
                f"{len(sub_df)} rows vs {len(ps['y_true'])} y_true entries."
            )
        # Confirm the yield values line up row-by-row (catches silent
        # dataframe re-orderings).
        if not np.allclose(sub_df["yield (%)"].values,
                            np.asarray(ps["y_true"], dtype=np.float64)):
            raise RuntimeError(
                f"y_true values for {substrate!r} do not match the filtered "
                "dataframe order.  Re-run 705 with --rerun-705."
            )

        preds = np.asarray(ps["hybrid_pred"], dtype=np.float64)
        actuals = sub_df["yield (%)"].astype(float).values
        mechanisms = sub_df["catalyst_system_type"].astype(str).values

        for j in range(len(sub_df)):
            rows.append({
                "substrate": substrate,
                "mechanism": mechanisms[j],
                "actual": float(actuals[j]),
                "predicted": float(preds[j]),
            })

    out_df = pd.DataFrame(rows, columns=["substrate", "mechanism",
                                          "actual", "predicted"])
    out_df["error"] = out_df["actual"] - out_df["predicted"]
    return out_df


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun-705", action="store_true",
                        help="Force a fresh 705 run before regenerating.")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help=f"Output CSV path (default: {DEFAULT_OUT}).")
    parser.add_argument("--data-csv", default=DATA_CSV,
                        help="Override the source co2_drfp_xtb_extended.csv.")
    parser.add_argument("--json", default=JSON_RESULTS,
                        help="Override the improved_loso_results.json path.")
    args = parser.parse_args(argv)

    os.chdir(PROJECT_ROOT)

    print("=" * 72)
    print("Regenerate loso_predictions.csv from 705 hybrid predictions")
    print("=" * 72)
    print(f"  data csv : {args.data_csv}")
    print(f"  json     : {args.json}")
    print(f"  out csv  : {args.out}")

    if not os.path.exists(args.json):
        print("[regenerate] JSON missing -> forcing rerun of 705.")
        args.rerun_705 = True

    rerun_705_if_requested(force=args.rerun_705)

    if not os.path.exists(args.json):
        raise FileNotFoundError(
            f"Expected JSON results at {args.json} even after rerun attempt."
        )

    df = load_filtered_dataframe(args.data_csv)
    print(f"  filtered dataset rows: {len(df)}  "
          f"substrates: {sorted(df['reactant_name'].unique())}")

    out_df = build_predictions_df(df, args.json)

    # Sanity statistics
    expected_total = int(df.shape[0])
    print(f"  rebuilt rows          : {len(out_df)} (expected {expected_total})")
    pred_std = out_df["predicted"].std()
    print(f"  predicted.std()       : {pred_std:.4f} "
          f"(yield %-scale; > 0.1 only guards against a constant predictor)")
    if pred_std <= 0.1:
        raise RuntimeError(
            "Predictions are still effectively constant – check 705 outputs."
        )

    out_df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[regenerate] Wrote {args.out} with {len(out_df)} rows.")

    # Quick per-(substrate, mechanism) variance spot check
    print("\nPer-(substrate, mechanism) prediction std (first 10 groups):")
    grouped = out_df.groupby(["substrate", "mechanism"])["predicted"].agg(
        ["count", "mean", "std"]
    )
    print(grouped.head(10).to_string())

    print("\n[regenerate] Done.")


if __name__ == "__main__":
    main()