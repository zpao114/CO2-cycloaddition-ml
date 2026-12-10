# -*- coding: utf-8 -*-
"""
pcl_ae_perfold_retrain.py
=========================
Task C — Empirical measurement of PCL-AE data-leakage magnitude in LOSO.

Background
----------
The paper claims PCL-AE latent features improve LOSO R² from -0.438 (F0
baseline, xTB-only) to +0.228.  But the production pipeline trains
``PCL-AE`` ONCE on the FULL dataset and then loads the cached
``results_pcl_ae/pcl_ae_latent.npy`` for downstream LOSO.  In LOSO, the
held-out substrate's DRFPs (and yield labels, via the property co-learning
loss) have already been seen by the encoder; the latent representation of
the test rows is therefore mildly contaminated.

The paper provides an *indirect* estimate of 0.01-0.03 R² units; we measure
it empirically by:

  1. Re-loading the cached latent (full-dataset trained PCL-AE).
  2. For each LOSO fold, **retraining** PCL-AE on the train-only subset,
     re-encoding both train and test through this freshly-trained encoder,
     training XGBoost on the per-fold latents, evaluating on test latents.

Comparing the two columns gives the empirical leakage.

Authority
---------
Single-seed, DIAGNOSTIC ONLY, no Standard-AE control.  Its "difference" column
is NOT the paper's Delta_protocol; that comes from
``pcl_ae_fair_comparison_multiseed.py`` (``delta_protocol.csv``).

Outputs
-------
results_pcl_ae_perfold/perfold_loso_r2.csv
  columns: substrate, cached_r2, perfold_r2, difference, n_train, n_test
results_pcl_ae_perfold/perfold_summary.txt
results_pcl_ae_perfold/perfold_loso_r2.json

Usage
-----
    python pcl_ae_perfold_retrain.py
    python pcl_ae_perfold_retrain.py --epochs 100        # faster
    python pcl_ae_perfold_retrain.py --epochs 150        # match cached
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
# Force UTF-8 stdout on Windows PowerShell (cp936 default)
if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    try:
        if hasattr(sys.stdout, "buffer"):
            sys.stdout = io.TextIOWrapper(
                sys.stdout.buffer, encoding="utf-8", errors="replace",
                line_buffering=not sys.stdout.isatty(),
            )
    except Exception:
        pass

PROJECT_ROOT = Path(os.environ.get(
    "CO2_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))))

# Add project root to sys.path so utils_benchmark + config are importable
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import BEST_LAMBDA_PROP, BEST_LATENT_DIM, PCL_AE_EPOCHS      # noqa: E402
from eval_protocol.features import fold_standardize          # noqa: E402
from eval_protocol.nets import (PropertyCoLearningAE,  # noqa: E402
                                train_pcl_ae_model as _canonical_train_pcl)
from utils_rxn import read_drfp                            # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_CSV = PROJECT_ROOT / "results" / "results_cho_diagnostic" / "co2_drfp_xtb_extended.csv"
PCL_DIR = PROJECT_ROOT / "results_pcl_ae"
PCL_LATENT_NPY = PCL_DIR / "pcl_ae_latent.npy"
PCL_ROWID_CSV = PCL_DIR / "row_id.csv"

OUT_DIR = PROJECT_ROOT / "results_pcl_ae_perfold"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants — match the production pipeline byte-for-byte
# ---------------------------------------------------------------------------
LATENT_DIM = int(BEST_LATENT_DIM)        # 128
LAMBDA_PROP = float(BEST_LAMBDA_PROP)    # 200.0 (or whatever the ablation found)
SEED = 42

# XGBoost hyperparameters — match 705_improved_loso.py / 304_statistical_significance.py
XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=SEED,
    n_jobs=-1,
    verbosity=0,
)

DEFAULT_EPOCHS = PCL_AE_EPOCHS   # same budget as the cached (frozen) latent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Substrates — match MECHANISM_GROUPS in src/utils_features.py
# ---------------------------------------------------------------------------
MECHANISM_GROUPS = {
    "internal_epoxides": ["Cyclohexene oxide"],
    "terminal_epoxides": [
        "Epichlorohydrin", "Isopropyl glycidyl ether", "Propylene oxide",
        "Styrene oxide",
    ],
}


# ===================================================================
# Logging
# ===================================================================
def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S", stream=sys.stderr, force=True,
    )


log = logging.getLogger("pcl_ae_perfold")


# ===================================================================
# Reproducibility helpers
# ===================================================================
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===================================================================
# Data loading — exact match to train_pcl_ae.load_features()
# ===================================================================
def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Load co2_drfp_xtb_extended.csv, filter valid rows, return (df, DRFP).

    Returns:
        df:  filtered dataframe (length n)
        X_drfp: RAW DRFP, shape (n, 2048), float32 (scaled per fold)
    """
    log.info("Loading data from %s", DATA_CSV)
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
    df = df[df["extraction_status"] == "valid"].copy()
    df = df.dropna(subset=["yield (%)"])
    df = df[df["yield (%)"] > 0].reset_index(drop=True)
    log.info("  %d valid rows", len(df))

    log.info("Decoding DRFP ...")
    arr = []
    for s in df["drfp"]:
        fp = read_drfp(s)
        if fp is None or fp.size == 0:
            arr.append(np.zeros(2048, dtype=np.float32))
        else:
            arr.append(fp.astype(np.float32))
    X_drfp = np.stack(arr).astype(np.float32)
    log.info("  DRFP shape: %s", X_drfp.shape)

    # RAW DRFP: the per-fold arm standardises on the training fold only
    # (run_perfold -> fold_standardize).  The cached latent was produced by the
    # legacy full-table scaling and is the "frozen" reference arm.
    return df, X_drfp


def load_cached_pcl_latent(df: pd.DataFrame) -> np.ndarray:
    """Return cached PCL latent sliced to match df row order via row_id.

    Mirrors the convention used by 304_statistical_significance.py and
    generate_year_ood_benchmark.py:
        latent[k]  ↔  master-CSV row whose row_id == row_id.csv[k]
    """
    z_all = np.load(PCL_LATENT_NPY).astype(np.float64)
    pcl_rid = pd.read_csv(PCL_ROWID_CSV)["row_id"].tolist()
    pcl_idx_map = pd.DataFrame({"row_id": pcl_rid, "z_idx": range(len(pcl_rid))})
    merged = df.merge(pcl_idx_map, on="row_id", how="left")
    assert merged["z_idx"].notna().all(), "Some rows missing from pcl_ae_latent.npy"
    z_aligned = z_all[merged["z_idx"].values.astype(int)]
    return z_aligned.astype(np.float32)


# ===================================================================
# PCL-AE training — mirrors utils_benchmark.train_pcl_ae() exactly,
# but returns the trained MODEL so we can encode held-out test data.
# ===================================================================
def train_pcl_ae_model(
    X: np.ndarray, y: np.ndarray,
    latent_dim: int = LATENT_DIM,
    lambda_prop: float = LAMBDA_PROP,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = 128,
    lr: float = 1e-3,
    pos_weight: float = 10.0,
    seed: int = SEED,
) -> PropertyCoLearningAE:
    """Thin wrapper over ``eval_protocol.nets.train_pcl_ae_model`` (single canonical
    trainer).  Global RNGs are seeded here exactly as the legacy copy did, so the
    random stream is unchanged.  ``lambda_prop`` is written to ``model.lambda_prop_``."""
    set_seed(seed)
    return _canonical_train_pcl(X, y, latent_dim, float(lambda_prop), epochs, batch_size,
                                lr, pos_weight, seed=None, device=DEVICE)


def encode_with_model(model: PropertyCoLearningAE, X: np.ndarray) -> np.ndarray:
    """Encode X through a (frozen, eval-mode) PCL-AE encoder."""
    model.eval()
    with torch.no_grad():
        z = model.encode(torch.FloatTensor(X).to(DEVICE)).cpu().numpy()
    return z.astype(np.float32)


# ===================================================================
# LOSO split — exact match to 705_improved_loso.py (MechanismAwareLOSO)
# ===================================================================
class MechanismAwareLOSO:
    """Minimal local copy of src.utils_features.MechanismAwareLOSO.

    Behaviour:
      - For an internal_epoxides held-out substrate (e.g. CHO): train on
        terminal_epoxides only (chemically-motivated: cross-mechanism).
      - For a terminal_epoxides held-out substrate: train on everything else.
    """

    def __init__(self, substrates: np.ndarray, mechanism_groups: dict):
        self.substrates = np.asarray(substrates)
        sub2grp: dict[str, str] = {}
        for g, ss in mechanism_groups.items():
            for s in ss:
                sub2grp[s] = g
        self.groups = np.array([sub2grp.get(s, "other") for s in self.substrates])

    def split(self, held: str):
        test_mask = self.substrates == held
        g = self.groups[test_mask][0]
        if g == "internal_epoxides":
            train_mask = self.groups == "terminal_epoxides"
        else:
            train_mask = ~test_mask
        return train_mask, test_mask


def xgb_predict(
    Z_tr: np.ndarray, y_tr: np.ndarray,
    Z_te: np.ndarray, y_te: np.ndarray,
    params: dict = XGB_PARAMS,
) -> tuple[float, float, np.ndarray]:
    """Train XGBoost on (Z_tr, y_tr), predict Z_te; return (R², MAE, preds)."""
    import xgboost as xgb_lib  # local import keeps top-level clean
    model = xgb_lib.XGBRegressor(**params)
    model.fit(Z_tr, y_tr)
    pred = model.predict(Z_te)
    pred = np.clip(pred, 0.0, 1.0)
    return (
        float(r2_score(y_te, pred)),
        float(mean_absolute_error(y_te, pred)),
        pred,
    )


# ===================================================================
# Per-fold experiment
# ===================================================================
def run_perfold(
    df: pd.DataFrame,
    X_drfp: np.ndarray,
    z_cached: np.ndarray,
    y: np.ndarray,
    epochs: int,
) -> list[dict]:
    """Run the per-fold experiment; return list of per-substrate result dicts."""
    substrates = sorted(df["reactant_name"].unique())
    loso = MechanismAwareLOSO(df["reactant_name"].values, MECHANISM_GROUPS)

    rows: list[dict] = []
    for held in substrates:
        t0 = time.time()
        train_mask, test_mask = loso.split(held)
        n_train = int(train_mask.sum())
        n_test = int(test_mask.sum())
        if n_test < 10:
            log.warning("  Skipping %s: n_test=%d < 10", held, n_test)
            continue

        # Sanity: train and test are disjoint
        assert not (train_mask & test_mask).any(), "Train/test overlap!"

        # ---- (A) Cached-latent baseline: use pre-trained PCL-AE on full data
        Z_tr_cached = z_cached[train_mask]
        Z_te_cached = z_cached[test_mask]
        cached_r2, cached_mae, _ = xgb_predict(
            Z_tr_cached, y[train_mask], Z_te_cached, y[test_mask]
        )

        # ---- (B) Per-fold PCL-AE: train encoder on train-only, encode test
        X_drfp_tr, X_drfp_te = fold_standardize(X_drfp[train_mask], X_drfp[test_mask])
        y_tr = y[train_mask]

        model = train_pcl_ae_model(
            X_drfp_tr, y_tr,
            latent_dim=LATENT_DIM, lambda_prop=LAMBDA_PROP,
            epochs=epochs, batch_size=128, lr=1e-3, pos_weight=10.0, seed=SEED,
        )
        Z_tr_pf = encode_with_model(model, X_drfp_tr)
        Z_te_pf = encode_with_model(model, X_drfp_te)
        perfold_r2, perfold_mae, _ = xgb_predict(
            Z_tr_pf, y[train_mask], Z_te_pf, y[test_mask]
        )

        diff = cached_r2 - perfold_r2
        rows.append({
            "substrate": held,
            "n_train": n_train,
            "n_test": n_test,
            "cached_r2": cached_r2,
            "cached_mae": cached_mae,
            "perfold_r2": perfold_r2,
            "perfold_mae": perfold_mae,
            "difference": diff,
        })
        log.info(
            "  %-25s  n_tr=%4d  n_te=%4d  cached_R²=%+.4f  perfold_R²=%+.4f  Δ=%+.4f  (%.1fs)",
            held, n_train, n_test, cached_r2, perfold_r2, diff, time.time() - t0,
        )

    return rows


def aggregate(rows: list[dict]) -> dict:
    """Compute aggregate R² / MAE by concatenating predictions (n_test-weighted).

    Equivalent to the 'overall' column of an LOSO report."""
    # Per-fold records store R²/MAE but not predictions; we fall back to
    # the unweighted mean of per-fold R² for the headline number, which
    # is the convention used by 705_improved_loso.py.
    cached = np.array([r["cached_r2"] for r in rows])
    pf = np.array([r["perfold_r2"] for r in rows])
    cached_mae = np.array([r["cached_mae"] for r in rows])
    pf_mae = np.array([r["perfold_mae"] for r in rows])
    return {
        "n_folds": len(rows),
        "mean_cached_r2": float(cached.mean()),
        "std_cached_r2": float(cached.std(ddof=1)) if len(cached) > 1 else 0.0,
        "mean_perfold_r2": float(pf.mean()),
        "std_perfold_r2": float(pf.std(ddof=1)) if len(pf) > 1 else 0.0,
        "mean_diff": float((cached - pf).mean()),
        "mean_cached_mae": float(cached_mae.mean()),
        "mean_perfold_mae": float(pf_mae.mean()),
    }


def make_report(rows: list[dict], agg: dict, epochs: int) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("Task C — Empirical PCL-AE data-leakage measurement in LOSO")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Per-fold epochs: {epochs}    latent_dim={LATENT_DIM}    "
                 f"lambda_prop={LAMBDA_PROP}")
    lines.append("")
    lines.append("Per-substrate R² comparison:")
    lines.append("-" * 70)
    lines.append(f"  {'substrate':<26}{'n_tr':>6}{'n_te':>6}"
                 f"  {'cached_R²':>10}{'perfold_R²':>12}{'Δ (leakage)':>14}")
    for r in rows:
        lines.append(
            f"  {r['substrate']:<26}{r['n_train']:>6}{r['n_test']:>6}"
            f"  {r['cached_r2']:>+10.4f}{r['perfold_r2']:>+12.4f}"
            f"  {r['difference']:>+14.4f}"
        )
    lines.append("-" * 70)
    lines.append("")
    lines.append("Aggregate (mean over folds):")
    lines.append(f"  cached   mean R² = {agg['mean_cached_r2']:+.4f} "
                 f"(std {agg['std_cached_r2']:.4f}, MAE {agg['mean_cached_mae']:.4f})")
    lines.append(f"  per-fold mean R² = {agg['mean_perfold_r2']:+.4f} "
                 f"(std {agg['std_perfold_r2']:.4f}, MAE {agg['mean_perfold_mae']:.4f})")
    lines.append(f"  leakage ΔR²      = {agg['mean_diff']:+.4f}  "
                 f"(cached − per-fold)")
    lines.append("")
    lines.append("Verdict:")
    if abs(agg["mean_diff"]) < 0.03:
        lines.append("  Leakage is SMALL (<0.03 R² units) — within the paper's indirect estimate.")
    elif abs(agg["mean_diff"]) < 0.10:
        lines.append("  Leakage is MODERATE (0.03-0.10 R² units) — larger than the paper's indirect estimate.")
    else:
        lines.append("  Leakage is LARGE (≥0.10 R² units) — substantially larger than the paper's indirect estimate.")
    lines.append("=" * 72)
    return "\n".join(lines)


# ===================================================================
# CLI
# ===================================================================
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Empirical measurement of PCL-AE data leakage in LOSO.",
    )
    p.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS,
        help=f"Per-fold PCL-AE training epochs (default {DEFAULT_EPOCHS}; "
             f"production cached latent uses 150).",
    )
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    log.info("=" * 72)
    log.info("  Task C — Empirical PCL-AE LOSO leakage measurement")
    log.info("  device=%s   epochs=%d   latent_dim=%d   lambda_prop=%s",
             DEVICE, args.epochs, LATENT_DIM, LAMBDA_PROP)
    log.info("=" * 72)

    t_start = time.time()

    df, X_drfp = load_data()
    y = (df["yield (%)"].to_numpy(dtype=np.float32) / 100.0)

    log.info("Loading cached PCL latent from %s ...", PCL_LATENT_NPY)
    z_cached = load_cached_pcl_latent(df)
    log.info("  z_cached shape: %s", z_cached.shape)

    rows = run_perfold(df, X_drfp, z_cached, y, epochs=args.epochs)
    agg = aggregate(rows)

    # ---- Persist outputs ----
    csv_path = OUT_DIR / "perfold_loso_r2.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    log.info("Saved per-fold CSV: %s", csv_path)

    json_path = OUT_DIR / "perfold_loso_r2.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "epochs": args.epochs,
                "latent_dim": LATENT_DIM,
                "lambda_prop": LAMBDA_PROP,
                "seed": SEED,
                "device": str(DEVICE),
                "xgb_params": XGB_PARAMS,
            },
            "per_fold": rows,
            "aggregate": agg,
        }, f, indent=2, ensure_ascii=False)
    log.info("Saved per-fold JSON: %s", json_path)

    report = make_report(rows, agg, epochs=args.epochs)
    report_path = OUT_DIR / "perfold_summary.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    log.info("Saved report: %s", report_path)

    # Echo the headline numbers to stderr (parent agent will capture)
    print(report)
    log.info("Total wall-clock: %.1fs", time.time() - t_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())