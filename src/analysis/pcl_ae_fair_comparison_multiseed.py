# -*- coding: utf-8 -*-
"""
pcl_ae_fair_comparison_multiseed.py
====================================
**Task C v3 — multi-seed (5 seeds) of the 2×2 fair comparison.**

The single-seed `pcl_ae_fair_comparison.py` gives a single point estimate
for each of the 4 cells; without multiple seeds we have no confidence
interval on the headline protocol-inflation number (Delta_protocol = C1 - C3
for PCL-AE, C2 - C4 for the label-free Standard AE).

This wrapper runs the inner 2×2 grid at 5 seeds:
    * seed 42   (matches the production single-seed result; control)
    * seed 2024 (independent seed, no overlap with seed 42)
    * seed 7    (independent seed)
    * seed 9998 (new)
    * seed 7777 (new)

For each seed:
    - The cached (frozen) latent is the same on-disk latent (the full-data
      trained encoder); Cell 1 / Cell 2 re-fit only the XGBoost regressor at
      each seed on that fixed latent.
    - The per-fold encoders (Cell 3 / Cell 4) are retrained at each seed and
      the XGBoost regressor is re-fit at the same seed.
    - Delta_protocol is therefore a strictly paired per-seed difference
      (same LOSO folds, same regressor, same XGB seed in both arms).  The
      frozen arm samples only the regressor seed, not the seed of the
      full-data encoder (one cached encoder, as produced by the pipeline).

This produces:
    - per-fold × seed table for Cell 3 and Cell 4
    - aggregate mean ± SD across seeds for C3−C4 and C1−C3

The output is saved to ``results_pcl_ae_fair_comparison_multiseed/``.

AUTHORITATIVE PRODUCER of Delta_protocol (C1-C3, C2-C4) and Delta_honest
(C3-C4).  Every Delta_protocol / Delta_honest number quoted in the paper must
come from ``multiseed_summary.json`` / ``delta_protocol.csv`` in that folder.
``pcl_ae_fair_comparison.py`` (single seed) is kept only as the producer of
``std_ae_cached_latent.npy``; ``eval_controls_audit.py`` reports the different
quantity Delta_label (frozen vs transductive_x).
"""
from __future__ import annotations
import io
import json
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from config import BEST_LAMBDA_PROP, BEST_LATENT_DIM, PCL_AE_EPOCHS
from eval_protocol.features import fold_standardize
from eval_protocol.stats import paired_seed_test
from utils_features import MechanismAwareLOSO, MECHANISM_GROUPS

# Reuse the inner pipeline functions from the single-seed script.
sys.path.insert(0, os.path.dirname(__file__))
from pcl_ae_fair_comparison import (
    load_data, load_cached_pcl_latent,
    train_pcl_ae_model, encode_with_model,
    XGB_PARAMS,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "results_pcl_ae_fair_comparison_multiseed")
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 2024, 7, 9998, 7777]  # 5-seed: 2 new seeds added for expanded audit
EPOCHS = PCL_AE_EPOCHS   # same budget as the cached (frozen) latent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
    force=True,
)
log = logging.getLogger("fair_comparison_multiseed")


def xgb_predict(
    Z_tr: np.ndarray, y_tr: np.ndarray,
    Z_te: np.ndarray, y_te: np.ndarray,
    seed: int,
) -> tuple[float, float, np.ndarray]:
    """Train XGB (max_depth=6, paper LOSO protocol) with a given seed; return (R², MAE, preds)."""
    params = {k: v for k, v in XGB_PARAMS.items() if k not in ("random_state", "n_estimators")}
    model = xgb.XGBRegressor(
        **params,
        random_state=seed,
        n_estimators=400,
    )
    model.fit(Z_tr, y_tr)
    pred = np.clip(model.predict(Z_te), 0.0, 1.0)
    from sklearn.metrics import mean_absolute_error, r2_score
    return (
        float(r2_score(y_te, pred)),
        float(mean_absolute_error(y_te, pred)),
        pred,
    )


def main():
    log.info("=== Task C v3: 5-seed multi-seed audit of 2x2 fair comparison ===")
    log.info("Seeds: %s; per-fold epochs: %d", SEEDS, EPOCHS)
    log.info("Cell 1 / Cell 2: cached latent, XGB re-fit per seed.")
    log.info("Cell 3 / Cell 4: per-fold encoders + XGB per seed (paired with C1 / C2).")

    t0 = time.time()

    # ---- Load data and cached latents once ----
    df, X_drfp = load_data()
    y = df["yield (%)"].to_numpy(dtype=np.float32) / 100.0

    z_pcl_cached = load_cached_pcl_latent(df)
    # Standard-AE cached: load if present, else train once
    std_cached_path = os.path.join(
        PROJECT_ROOT, "results_pcl_ae_fair_comparison",
        "std_ae_cached_latent.npy")
    std_cached_path = os.path.normpath(std_cached_path)
    meta_path = std_cached_path[:-len(".npy")] + ".meta.json"
    if os.path.exists(std_cached_path):
        z_std_cached = np.load(std_cached_path).astype(np.float32)
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
        if z_std_cached.shape[0] != len(df) or meta.get("epochs") != EPOCHS:
            log.error("Cached Standard-AE latent is stale (rows=%d vs %d, epochs=%s vs %d) — "
                      "rerun pcl_ae_fair_comparison.py.",
                      z_std_cached.shape[0], len(df), meta.get("epochs"), EPOCHS)
            sys.exit(1)
        log.info("Loaded cached Standard-AE latent from %s", std_cached_path)
    else:
        log.error("Cached Standard-AE latent not found at %s — run "
                  "pcl_ae_fair_comparison.py first to produce it.", std_cached_path)
        sys.exit(1)

    # ---- Cell 1 / Cell 2: cached latent, XGB re-fit at every seed ----
    loso = MechanismAwareLOSO(df["reactant_name"].values, MECHANISM_GROUPS)
    substrates = sorted(df["reactant_name"].unique())

    cached_seed_rows = []
    for seed in SEEDS:
        for held in substrates:
            train_mask, test_mask = loso.get_train_val_split(held)
            n_test = int(test_mask.sum())
            if n_test < 10:
                continue
            y_tr, y_te = y[train_mask], y[test_mask]
            r2_1, mae_1, _ = xgb_predict(
                z_pcl_cached[train_mask], y_tr, z_pcl_cached[test_mask], y_te, seed=seed)
            r2_2, mae_2, _ = xgb_predict(
                z_std_cached[train_mask], y_tr, z_std_cached[test_mask], y_te, seed=seed)
            cached_seed_rows.append({
                "seed": seed, "substrate": held,
                "n_train": int(train_mask.sum()), "n_test": n_test,
                "r2_c1": r2_1, "mae_c1": mae_1, "r2_c2": r2_2, "mae_c2": mae_2})
    cached_seed_df = pd.DataFrame(cached_seed_rows)
    # Per-substrate table averaged over seeds (consumed by fig_rsep_main panel B)
    cached_df = (cached_seed_df.drop(columns="seed")
                 .groupby("substrate", as_index=False).mean(numeric_only=True))

    # ---- Cell 3 / Cell 4 across seeds ----
    per_seed_rows = []
    for seed in SEEDS:
        log.info("──── Seed %d ────", seed)
        for held in substrates:
            train_mask, test_mask = loso.get_train_val_split(held)
            n_train = int(train_mask.sum())
            n_test = int(test_mask.sum())
            if n_test < 10:
                continue
            y_tr = y[train_mask]
            y_te = y[test_mask]

            t1 = time.time()
            Xd_tr, Xd_te = fold_standardize(X_drfp[train_mask], X_drfp[test_mask])
            m_pcl = train_pcl_ae_model(
                Xd_tr, y_tr,
                lambda_prop=float(BEST_LAMBDA_PROP), epochs=EPOCHS, seed=seed)
            z_tr_pcl = encode_with_model(m_pcl, Xd_tr)
            z_te_pcl = encode_with_model(m_pcl, Xd_te)
            r2_3, mae_3, _ = xgb_predict(
                z_tr_pcl, y_tr, z_te_pcl, y_te,
                seed=seed)

            # Cell 4: Standard-AE per-fold
            m_std = train_pcl_ae_model(
                Xd_tr, None,
                lambda_prop=0.0, epochs=EPOCHS, seed=seed)
            z_tr_std = encode_with_model(m_std, Xd_tr)
            z_te_std = encode_with_model(m_std, Xd_te)
            r2_4, mae_4, _ = xgb_predict(
                z_tr_std, y_tr, z_te_std, y_te,
                seed=seed)

            log.info("  seed=%d %s: C3=%+.4f C4=%+.4f (Δ=%+.4f) t=%.1fs",
                     seed, held, r2_3, r2_4, r2_3 - r2_4,
                     time.time() - t1)

            per_seed_rows.append({
                "seed": seed, "substrate": held,
                "n_train": n_train, "n_test": n_test,
                "r2_c3": r2_3, "mae_c3": mae_3,
                "r2_c4": r2_4, "mae_c4": mae_4,
                "delta_c3_c4": r2_3 - r2_4,
            })

    # ---- Persist ----
    seed_df = pd.DataFrame(per_seed_rows)

    cached_df.to_csv(os.path.join(OUT_DIR, "cached_cells.csv"),
                     index=False, encoding="utf-8-sig")
    cached_seed_df.to_csv(os.path.join(OUT_DIR, "cached_per_seed.csv"),
                          index=False, encoding="utf-8-sig")
    seed_df.to_csv(os.path.join(OUT_DIR, "perfold_per_seed.csv"),
                   index=False, encoding="utf-8-sig")

    # ---- Aggregate ----
    # Seed-level series (mean over LOSO folds within each seed) for all four cells.
    c1_per_seed = cached_seed_df.groupby("seed")["r2_c1"].mean().reindex(SEEDS)
    c2_per_seed = cached_seed_df.groupby("seed")["r2_c2"].mean().reindex(SEEDS)
    c3_per_seed = seed_df.groupby("seed")["r2_c3"].mean().reindex(SEEDS)
    c4_per_seed = seed_df.groupby("seed")["r2_c4"].mean().reindex(SEEDS)

    c1_mean, c1_std = float(c1_per_seed.mean()), float(cached_df["r2_c1"].std(ddof=1))
    c2_mean, c2_std = float(c2_per_seed.mean()), float(cached_df["r2_c2"].std(ddof=1))
    c3_mean, c3_std = float(c3_per_seed.mean()), float(c3_per_seed.std(ddof=1))
    c4_mean, c4_std = float(c4_per_seed.mean()), float(c4_per_seed.std(ddof=1))

    honest_per_seed = (c3_per_seed - c4_per_seed).values
    honest_mean = float(honest_per_seed.mean())
    honest_std = float(honest_per_seed.std(ddof=1))

    # Strictly paired per-seed differences (same folds, same regressor seed).
    leak_per_seed = (c1_per_seed - c3_per_seed).values
    leak_mean = float(leak_per_seed.mean())
    leak_std = float(leak_per_seed.std(ddof=1))
    std_leak_per_seed = (c2_per_seed - c4_per_seed).values

    # Sensitivity tests on (seed, substrate) pairs.  The 5 seeds x 5 substrates = 25
    # pairs are NOT independent: the independent unit of a LOSO split is the held-out
    # substrate (seeds only re-seed the regressor / AE init), so the 25-pair p-value is
    # anti-conservative.  Reported next to the 5-seed and the 5-substrate versions.
    def _pair_tests(a_df, b_df, col_a, col_b):
        m = a_df[["seed", "substrate", col_a]].merge(
            b_df[["seed", "substrate", col_b]], on=["seed", "substrate"],
            how="inner", validate="one_to_one")
        by_sub = m.groupby("substrate")[[col_a, col_b]].mean()
        d_sub = by_sub[col_a] - by_sub[col_b]
        return {
            "paired_test_25pairs": {
                **paired_seed_test(m[col_a].values, m[col_b].values),
                "caveat": "pairs are not independent (same substrate across seeds, same "
                          "seed across substrates); sensitivity analysis only, "
                          "not a substitute for a cluster bootstrap over substrates",
            },
            "substrate_level": {
                **paired_seed_test(by_sub[col_a].values, by_sub[col_b].values),
                "n_positive": int((d_sub > 0).sum()),
                "per_substrate": {k: float(v) for k, v in d_sub.items()},
                "note": "seed-averaged, one pair per held-out substrate (the independent "
                        "unit); with n=5 the smallest attainable two-sided Wilcoxon p is 0.0625",
            },
        }

    pair_tests_pcl = _pair_tests(cached_seed_df, seed_df, "r2_c1", "r2_c3")
    pair_tests_std = _pair_tests(cached_seed_df, seed_df, "r2_c2", "r2_c4")
    pair_tests_honest = _pair_tests(seed_df, seed_df, "r2_c3", "r2_c4")

    # Protocol-attributable inflation, both arms.
    #   Delta_protocol = R2(pretrain_frozen) - R2(per-fold retrain)
    delta_protocol = {
        "definition": "R2(pretrain_frozen cached latent) - R2(per-fold retrained latent), "
                      "same LOSO split, same regressor; three views: seed-paired "
                      "(paired_test) / substrate-paired (substrate_level) / "
                      "(seed, substrate) sensitivity (paired_test_25pairs)",
        "PCL-AE": {"cells": "C1 - C3",
                   "mean": leak_mean, "std": leak_std,
                   "per_seed": leak_per_seed.tolist(),
                   "paired_test": paired_seed_test(c1_per_seed.values, c3_per_seed.values),
                   **pair_tests_pcl},
        "StdAE": {"cells": "C2 - C4",
                  "mean": float(std_leak_per_seed.mean()),
                  "std": float(std_leak_per_seed.std(ddof=1)),
                  "per_seed": std_leak_per_seed.tolist(),
                  "paired_test": paired_seed_test(c2_per_seed.values, c4_per_seed.values),
                  **pair_tests_std},
    }
    pd.DataFrame([
        {"arm": arm, "cells": v["cells"], "seed": s, "delta_protocol": d}
        for arm, v in (("PCL-AE", delta_protocol["PCL-AE"]),
                       ("StdAE", delta_protocol["StdAE"]))
        for s, d in zip(SEEDS, v["per_seed"])
    ]).to_csv(os.path.join(OUT_DIR, "delta_protocol.csv"),
              index=False, encoding="utf-8-sig")

    summary = {
        "producer": "pcl_ae_fair_comparison_multiseed.py",
        "authoritative_for": ["delta_protocol", "delta_honest"],
        "delta_protocol": delta_protocol,
        "config": {
            "seeds": SEEDS,
            "per_fold_epochs": EPOCHS,
            "xgb_n_estimators": 400,
            "std_r2_note": "C1/C2: SD over LOSO substrates of the seed-averaged R2; "
                           "C3/C4: SD over seeds of the fold-averaged R2 "
                           "(different sources of spread, not directly comparable)",
        },
        "cells": {
            "Cell 1 PCL-AE_cached":   {"mean_r2": c1_mean, "std_r2": c1_std,
                                        "n_folds": len(cached_df),
                                        "per_seed": c1_per_seed.tolist(),
                                        "median_r2": float(np.median(c1_per_seed.values))},
            "Cell 2 StdAE_cached":    {"mean_r2": c2_mean, "std_r2": c2_std,
                                        "n_folds": len(cached_df),
                                        "per_seed": c2_per_seed.tolist(),
                                        "median_r2": float(np.median(c2_per_seed.values))},
            "Cell 3 PCL-AE_perfold":  {"mean_r2": c3_mean, "std_r2": c3_std,
                                        "per_seed": c3_per_seed.tolist(),
                                        "median_r2": float(np.median(c3_per_seed.values))},
            "Cell 4 StdAE_perfold":   {"mean_r2": c4_mean, "std_r2": c4_std,
                                        "per_seed": c4_per_seed.tolist(),
                                        "median_r2": float(np.median(c4_per_seed.values))},
        },
        "contrasts": {
            "C3_minus_C4_honest_gain": {
                "mean": honest_mean,
                "std": honest_std,
                "median": float(np.median(honest_per_seed)),
                "per_seed": honest_per_seed.tolist(),
                "paired_test": paired_seed_test(c3_per_seed.values, c4_per_seed.values),
                **pair_tests_honest,
            },
            "C1_minus_C3_PCL_AE_leakage": {
                "mean": leak_mean,
                "std": leak_std,
                "median": float(np.median(leak_per_seed)),
                "per_seed": leak_per_seed.tolist(),
            },
        },
        "outlier_note": "Cell 4 (Standard-AE, per-fold) can diverge numerically for a single "
                        "(seed, substrate) pair, which pulls the seed-mean; report the median "
                        "next to the mean for Cell 4 and for C3-C4.",
    }
    with open(os.path.join(OUT_DIR, "multiseed_summary.json"),
              "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log.info("\nMulti-seed summary:")
    log.info("  Cell 1 mean=%+.4f std=%.4f", c1_mean, c1_std)
    log.info("  Cell 2 mean=%+.4f std=%.4f", c2_mean, c2_std)
    log.info("  Cell 3 per seed: %s  ->  mean=%+.4f std=%.4f",
             [round(x, 4) for x in c3_per_seed.values], c3_mean, c3_std)
    log.info("  Cell 4 per seed: %s  ->  mean=%+.4f std=%.4f",
             [round(x, 4) for x in c4_per_seed.values], c4_mean, c4_std)
    log.info("  Honest gain (C3 - C4) per seed: %s  ->  mean=%+.4f std=%.4f",
             [round(x, 4) for x in honest_per_seed], honest_mean, honest_std)
    log.info("  PCL-AE leakage (C1 - C3) per seed: %s  ->  mean=%+.4f std=%.4f",
             [round(x, 4) for x in leak_per_seed], leak_mean, leak_std)

    for name, p5, pt in (
            ("Delta_protocol PCL-AE (C1-C3)", delta_protocol["PCL-AE"]["paired_test"], pair_tests_pcl),
            ("Delta_protocol StdAE  (C2-C4)", delta_protocol["StdAE"]["paired_test"], pair_tests_std),
            ("Delta_honest          (C3-C4)", paired_seed_test(c3_per_seed.values, c4_per_seed.values),
             pair_tests_honest)):
        p25, ps = pt["paired_test_25pairs"], pt["substrate_level"]
        log.info("  %s  Wilcoxon p: 5 seeds=%.4f | 25 pairs=%.2e (sensitivity) "
                 "| 5 substrates=%.4f (%d/%d positive)",
                 name, p5["wilcoxon_p"], p25["wilcoxon_p"], ps["wilcoxon_p"],
                 ps["n_positive"], ps["n"])

    log.info("\nTotal wall time: %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
