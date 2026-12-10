# -*- coding: utf-8 -*-
"""
701_per_substrate_shap_v2.py
============================
**701-series (canonical)**

Per-substrate LOCO SHAP analysis on the **XTB-only feature space**
(32-D: 14 raw XTB + 7 derived chemical indices + 6 reaction conditions +
5 mechanism one-hot), using the **identical** feature pipeline as
the v1 per-substrate analysis, so SHAP values match the original
``-25.15`` (CHO sub_homo_eV) magnitude.

Outputs (in ``results_step4_5_v2/per_substrate_shap_v2/``):
    * ``per_substrate_shap.csv``         -LOCO mean SHAP per (substrate, feature)
    * ``bootstrap_substrate_shap_ci.csv``-100-iter bootstrap CI per (substrate, feature)
    * ``per_substrate_top_features.csv`` -top-5 features per substrate with chem interp
    * ``shap_xtb_values.csv``            -global SHAP matrix (all data)
    * ``figs/per_substrate_shap_heatmap.png``
    * ``figs/shap_direction_flip.png``

CLI
---
    python 701_per_substrate_shap_v2.py [--n-bootstrap 100] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
INFRA_PATH = str(_SCRIPT_DIR)
if INFRA_PATH not in sys.path:
    sys.path.insert(0, INFRA_PATH)

# Sanity check that we can find xtb_shap_infra; if not, try via importlib
try:
    import xtb_shap_infra  # noqa: F401
except ModuleNotFoundError:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location(
        "xtb_shap_infra",
        str(_SCRIPT_DIR / "701_xtb_shap_infra.py"),
    )
    if _spec and _spec.loader:
        _mod = _ilu.module_from_spec(_spec)
        sys.modules["xtb_shap_infra"] = _mod
        _spec.loader.exec_module(_mod)

from xtb_shap_infra import (  # noqa: E402
    load_xtb_data, loco_xgb, bootstrap_shap_ci_xgb,
    get_feature_interpretation, SUBSTRATE_ORDER, CHO_NAME, OUT_BASE,
    logger,
)

OUT_DIR = OUT_BASE / "per_substrate_shap_v2"
FIG_DIR = OUT_DIR / "figs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def per_substrate_shap_table(df, X, names, y) -> pd.DataFrame:
    """LOCO SHAP for each substrate, returns full (substrate 脳 feature) table."""
    rows = []
    for sub in SUBSTRATE_ORDER:
        logger.info("  [LOCO] %s -n=%d", sub, int((df["reactant_name"] == sub).sum()))
        out = loco_xgb(df, X, names, y, sub)
        if out is None:
            continue
        for i, name in enumerate(names):
            rows.append({
                "substrate_held": sub,
                "feature": name,
                "n_test": out["n_test"],
                "mean_signed_shap": float(out["shap_mean"][i]),
                "mean_abs_shap": float(np.abs(out["shap_mean"][i])),
                "shap_std": float(out["shap_std"][i]),
                "r2": out["r2"],
            })
    return pd.DataFrame(rows)


def top_features_per_substrate(per_sub_df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """For each substrate, list top-k features by |mean SHAP| with chem interp."""
    rows = []
    for sub, grp in per_sub_df.groupby("substrate_held"):
        topk = grp.sort_values("mean_abs_shap", ascending=False).head(top_k)
        for rank, (_, r) in enumerate(topk.iterrows(), start=1):
            interp = get_feature_interpretation(r["feature"], r["mean_signed_shap"])
            rows.append({
                "substrate": sub,
                "rank": rank,
                "feature": r["feature"],
                "mean_abs_shap": r["mean_abs_shap"],
                "mean_signed_shap": r["mean_signed_shap"],
                "direction": interp["direction"],
                "interpretation": interp["interpretation"],
            })
    return pd.DataFrame(rows)


def plot_per_substrate_heatmap(per_sub_df: pd.DataFrame, out_path: Path, top_k: int = 15):
    top_feats = (per_sub_df.groupby("feature")["mean_abs_shap"].mean()
                 .sort_values(ascending=False).head(top_k).index.tolist())
    sub_df = per_sub_df[per_sub_df["feature"].isin(top_feats)]
    pivot = sub_df.pivot(index="feature", columns="substrate_held", values="mean_abs_shap")
    pivot = pivot.loc[top_feats]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(
        [c.replace(" oxide", "").replace(" Isopropyl glycidyl ether", "IGE")
         for c in pivot.columns], rotation=25, ha="right")
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=9)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 7 else "black")
    plt.colorbar(im, ax=ax, label="mean |SHAP| (test rows)")
    ax.set_title(f"Per-substrate SHAP magnitude -top {top_k} features\n"
                 "(XTB-only feature space; 701-series v2)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", out_path)


def plot_direction_flip(per_sub_df: pd.DataFrame, out_path: Path, top_k: int = 12):
    pivot = per_sub_df.pivot(index="feature", columns="substrate_held",
                             values="mean_signed_shap").fillna(0)
    top_feats = pivot.var(axis=1).sort_values(ascending=False).head(top_k).index.tolist()
    plot_df = pivot.loc[top_feats]
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.16
    x = np.arange(len(top_feats))
    for i, sub in enumerate(plot_df.columns):
        ax.bar(x + (i - 2) * width, plot_df[sub].values, width,
               label=sub.replace(" oxide", "").replace(" Isopropyl glycidyl ether", "IGE"))
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(top_feats, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Mean signed SHAP (percent yield units)")
    ax.set_title(f"SHAP value direction per substrate -top {top_k} highest-variance features")
    ax.legend(loc="best", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", out_path)


def main():
    parser = argparse.ArgumentParser(description="701 per-substrate SHAP (XTB-only)")
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_csv = OUT_DIR / "per_substrate_shap.csv"
    if out_csv.exists() and not args.force:
        logger.info("Outputs exist; pass --force to re-run")
        return

    logger.info("=== 701_per_substrate_shap_v2 (XTB-only feature space) ===")
    df, X, names, y = load_xtb_data(include_mech=True)

    # 1) LOCO SHAP table
    per_sub_df = per_substrate_shap_table(df, X, names, y)
    per_sub_df.to_csv(out_csv, index=False)
    logger.info("Saved: %s (%d rows)", out_csv, len(per_sub_df))

    # 2) Top-K features per substrate (with chem interpretation)
    top_df = top_features_per_substrate(per_sub_df)
    top_csv = OUT_DIR / "per_substrate_top_features.csv"
    top_df.to_csv(top_csv, index=False)
    logger.info("Saved: %s", top_csv)

    # 3) Bootstrap CI per (substrate 脳 feature), n=%d
    logger.info("=== Bootstrap CI (n=%d) per substrate 脳 feature ===", args.n_bootstrap)
    boot_rows = []
    for sub in SUBSTRATE_ORDER:
        mask = (df["reactant_name"].values == sub)
        if mask.sum() < 10:
            continue
        logger.info("  Bootstrap: %s (n=%d)", sub, int(mask.sum()))
        try:
            ci_df = bootstrap_shap_ci_xgb(
                X, y, mask, names,
                n_bootstrap=args.n_bootstrap, random_state=42,
            )
            for _, r in ci_df.iterrows():
                boot_rows.append({
                    "substrate": sub,
                    "feature": r["feat_name"],
                    "n_test": int(mask.sum()),
                    "mean_signed_shap": float(r["shap_mean"]),
                    "ci_95_lo": float(r["ci_lo"]),
                    "ci_95_hi": float(r["ci_hi"]),
                    "ci_width": float(r["ci_hi"] - r["ci_lo"]),
                    "sign": "positive" if r["shap_mean"] > 0 else "negative",
                    "p_zero": float(r["p_zero"]),
                    "n_boot": args.n_bootstrap,
                })
        except Exception as e:
            logger.error("  Bootstrap failed for %s: %s", sub, e)

    boot_df = pd.DataFrame(boot_rows)
    boot_csv = OUT_DIR / "bootstrap_substrate_shap_ci.csv"
    boot_df.to_csv(boot_csv, index=False)
    logger.info("Saved: %s (%d rows)", boot_csv, len(boot_df))

    # 4) Direction-flip table (mirror of original 701's flip_df)
    pivot_signed = per_sub_df.pivot(index="feature", columns="substrate_held",
                                    values="mean_signed_shap").fillna(0)
    flip_rows = []
    subs = list(pivot_signed.columns)
    for i, sa in enumerate(subs):
        for sb in subs[i + 1:]:
            diff = pivot_signed[sa] - pivot_signed[sb]
            abs_diff = np.abs(diff)
            n_flip = int((abs_diff > 1.0).sum())
            flip_rows.append({
                "sub_a": sa, "sub_b": sb,
                "n_features_total": int(pivot_signed.shape[0]),
                "n_features_strong_flip": n_flip,
                "frac_strong_flip": float(n_flip / pivot_signed.shape[0]),
                "max_abs_diff": float(abs_diff.max()),
                "max_abs_diff_feature": pivot_signed.index[abs_diff.argmax()],
            })
    flip_df = pd.DataFrame(flip_rows).sort_values("frac_strong_flip", ascending=False)
    flip_df.to_csv(OUT_DIR / "per_substrate_shap_direction.csv", index=False)

    # 5) Plots
    plot_per_substrate_heatmap(per_sub_df, FIG_DIR / "per_substrate_shap_heatmap.png")
    plot_direction_flip(per_sub_df, FIG_DIR / "shap_direction_flip.png")

    # 6) Top-features JSON (consumed by downstream scripts)
    summary = {
        "n_rows": int(len(df)),
        "n_features": int(len(names)),
        "n_substrates": int(df["reactant_name"].nunique()),
        "top_features_per_substrate": {
            sub: (per_sub_df[per_sub_df["substrate_held"] == sub]
                  .sort_values("mean_abs_shap", ascending=False)
                  .head(5)[["feature", "mean_abs_shap", "mean_signed_shap"]]
                  .to_dict(orient="records"))
            for sub in SUBSTRATE_ORDER
        },
        "strongest_direction_flips": flip_df.head(5).to_dict(orient="records"),
    }
    with open(OUT_DIR / "per_substrate_top_features_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 7) Global SHAP matrix (all data, full model)
    logger.info("=== Global SHAP (full model, all data) ===")
    try:
        from xtb_shap_infra import train_xgb_shap
        model, sv, _, _, safe_names = train_xgb_shap(X, y, X, names)
        global_df = pd.DataFrame(sv, columns=safe_names)
        global_df.insert(0, "row_index", np.arange(len(global_df)))
        global_df.insert(1, "reactant_name", df["reactant_name"].values)
        global_path = OUT_DIR / "shap_xtb_values.csv"
        global_df.to_csv(global_path, index=False)
        logger.info("Saved: %s (%s)", global_path, global_df.shape)

        # 8) shap_xtb_summary.json -- descriptive SHAP summary; 307 turns the
        #    full values matrix into a ranked importance table.
        #    Units: percent-yield points (y is 0-100 here).  mean_abs_shap is the
        #    mean over ALL rows of the in-sample global model (descriptive only).
        feat_cols = [c for c in global_df.columns if c not in ("row_index", "reactant_name")]
        mean_abs = global_df[feat_cols].abs().mean(axis=0).sort_values(ascending=False)
        summary_json = {
            "units": "percent_yield_points",
            "scope": "global in-sample model; descriptive ranking, not a generalisation estimate",
            "n_features": int(len(feat_cols)),
            "n_shap_samples": int(len(global_df)),
            "top_10": [
                {"rank": i + 1, "name": str(n), "mean_abs_shap": float(v)}
                for i, (n, v) in enumerate(mean_abs.head(10).items())
            ],
        }
        with open(OUT_DIR / "shap_xtb_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_json, f, indent=2, ensure_ascii=False)
        logger.info("Saved: %s", OUT_DIR / "shap_xtb_summary.json")
    except Exception as e:
        logger.error("Global SHAP step failed: %s", e)

    logger.info("All done. Outputs in %s", OUT_DIR)


if __name__ == "__main__":
    sys.exit(main() or 0)
