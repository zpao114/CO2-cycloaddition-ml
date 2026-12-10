# -*- coding: utf-8 -*-
"""
pcl_ae_fair_comparison.py
=========================
Task C (revised) — HONEST 2×2 measurement of PCL-AE's true contribution.

Question
--------
Does the *property supervision* of PCL-AE (λ > 0) really improve LOSO
R², or does the gain come from a Standard AE that happens to be
trained on more data (i.e. data leakage)?

The previous measurement (pcl_ae_perfold_retrain.py) compared CACHED
PCL-AE (full-data trained) vs PER-FOLD PCL-AE (train-only retrained)
and reported the gap as "leakage".  But it had no Standard-AE control,
so it could not separate:

    (a) leakage from re-using the cached latent of the held-out fold
        (a property of the *caching*, not of property supervision)
    (b) genuine benefit of the property loss (λ > 0 vs λ = 0)

Design
------
A 2 × 2 grid of XGBoost-on-latent LOSO evaluations:

                          cached latent (full-data)   per-fold latent (retrained)
    λ = config.BEST_LAMBDA_PROP  (PCL-AE)         Cell 1                         Cell 3
    λ =   0  (Standard AE)    Cell 2                         Cell 4

* Cell 1 — reproduces the paper's current practice (cached PCL-AE).
* Cell 2 — fair, no-property-supervision *baseline* (cached Standard AE).
* Cell 3 — the paper's claim, tested honestly (per-fold retrained).
* Cell 4 — fair per-fold control (per-fold Standard AE, λ = 0).

The KEY comparison is **Cell 3 − Cell 4**: same per-fold protocol,
the only difference is whether the property loss is on.  If this
gap is positive, property supervision gives real value.

Other comparisons:
* Cell 1 − Cell 3 = leakage of PCL-AE (cached − per-fold)
* Cell 2 − Cell 4 = leakage of Standard AE (cached − per-fold)
* Cell 1 − Cell 2 = PCL-AE's *apparent* gain (cached comparison)
* Cell 3 − Cell 4 = PCL-AE's *honest* gain (per-fold comparison)

Authority
---------
Single-seed, DIAGNOSTIC ONLY.  Delta_protocol / Delta_honest quoted in the
paper come from ``pcl_ae_fair_comparison_multiseed.py`` (5 seeds).  This
script's required product is ``std_ae_cached_latent.npy`` (read by the
multiseed script); do not cite its leakage contrasts in the manuscript.

Outputs
-------
results_pcl_ae_fair_comparison/fair_comparison.csv
  columns: substrate, cell, cached, lambda_value, n_train, n_test, r2, mae
results_pcl_ae_fair_comparison/summary.csv
  rows: cell, columns: cached, lambda, mean_r2, std_r2, mean_mae

Runtime
-------
About 15-20 minutes on a single CPU.

Usage
-----
    python pcl_ae_fair_comparison.py
    python pcl_ae_fair_comparison.py --epochs 80   # faster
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
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
# Force UTF-8 stdout on Windows PowerShell (cp936 default).
# Only apply at module *use* time (when running as main) — wrapping
# sys.stdout at import time breaks consumers that just want to import
# the module's functions.
if __name__ == "__main__" and sys.stdout.encoding \
        and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    try:
        if hasattr(sys.stdout, "buffer"):
            sys.stdout = io.TextIOWrapper(
                sys.stdout.buffer, encoding="utf-8", errors="replace",
                line_buffering=not sys.stdout.isatty(),
            )
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get(
    "CO2_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import BEST_LAMBDA_PROP, BEST_LATENT_DIM, PCL_AE_EPOCHS  # noqa: E402
from eval_protocol.features import fold_standardize, global_standardize  # noqa: E402
from eval_protocol.nets import (PropertyCoLearningAE,  # noqa: E402
                                train_pcl_ae_model as _canonical_train_pcl)
from utils_features import MechanismAwareLOSO, MECHANISM_GROUPS  # noqa: E402
from utils_rxn import read_drfp                        # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_CSV = PROJECT_ROOT / "results" / "results_cho_diagnostic" / "co2_drfp_xtb_extended.csv"
PCL_DIR = PROJECT_ROOT / "results_pcl_ae"
PCL_LATENT_NPY = PCL_DIR / "pcl_ae_latent.npy"
PCL_ROWID_CSV = PCL_DIR / "row_id.csv"

OUT_DIR = PROJECT_ROOT / "results_pcl_ae_fair_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants — match the production pipeline byte-for-byte
# ---------------------------------------------------------------------------
LATENT_DIM = int(BEST_LATENT_DIM)        # 128
LAMBDA_PROP = float(BEST_LAMBDA_PROP)    # from config.py
SEED = 42
DEFAULT_EPOCHS = PCL_AE_EPOCHS   # per-fold budget == cached (frozen) budget

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# XGBoost hyperparameters — same as the LOSO benchmark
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


# ═════════════════════════════════════════════════════════════════════════════
# Logging
# ═════════════════════════════════════════════════════════════════════════════
def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S", stream=sys.stderr, force=True,
    )


log = logging.getLogger("fair_comparison")


# ═════════════════════════════════════════════════════════════════════════════
# Reproducibility
# ═════════════════════════════════════════════════════════════════════════════
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═════════════════════════════════════════════════════════════════════════════
# Data loading
# ═════════════════════════════════════════════════════════════════════════════
def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Load CSV + DRFP, mirror pcl_ae_perfold_retrain.load_data()."""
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

    # RAW DRFP is returned.  Per-fold arms standardise on the training fold
    # (fold_standardize); the cached/full-data arm uses global_standardize,
    # which is the deliberately transductive legacy behaviour.
    return df, X_drfp


def load_cached_pcl_latent(df: pd.DataFrame) -> np.ndarray:
    """Slice cached PCL latent to match df row order via row_id.csv."""
    z_all = np.load(PCL_LATENT_NPY).astype(np.float64)
    pcl_rid = pd.read_csv(PCL_ROWID_CSV)["row_id"].tolist()
    pcl_idx_map = pd.DataFrame({"row_id": pcl_rid, "z_idx": range(len(pcl_rid))})
    merged = df.merge(pcl_idx_map, on="row_id", how="left")
    assert merged["z_idx"].notna().all(), "Some rows missing from pcl_ae_latent.npy"
    z_aligned = z_all[merged["z_idx"].values.astype(int)]
    return z_aligned.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# PCL-AE training (mirrors utils_benchmark.train_pcl_ae, returns model)
# ═════════════════════════════════════════════════════════════════════════════
def train_pcl_ae_model(
    X: np.ndarray,
    y: np.ndarray | None,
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


# ═════════════════════════════════════════════════════════════════════════════
# XGBoost helpers
# ═════════════════════════════════════════════════════════════════════════════
def xgb_predict(
    Z_tr: np.ndarray, y_tr: np.ndarray,
    Z_te: np.ndarray, y_te: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Train XGB on (Z_tr, y_tr), predict Z_te; return (R², MAE, preds)."""
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(Z_tr, y_tr)
    pred = model.predict(Z_te)
    pred = np.clip(pred, 0.0, 1.0)
    return (
        float(r2_score(y_te, pred)),
        float(mean_absolute_error(y_te, pred)),
        pred,
    )


# ═════════════════════════════════════════════════════════════════════════════
# 2 × 2 grid
# ═════════════════════════════════════════════════════════════════════════════
def run_fair_comparison(
    df: pd.DataFrame,
    X_drfp: np.ndarray,
    y: np.ndarray,
    z_pcl_cached: np.ndarray,
    z_std_cached: np.ndarray,
    epochs: int,
) -> list[dict]:
    """Run the 2×2 grid for every LOSO fold. Return list of result dicts."""
    loso = MechanismAwareLOSO(df["reactant_name"].values, MECHANISM_GROUPS)
    substrates = sorted(df["reactant_name"].unique())
    rows: list[dict] = []

    for held in substrates:
        train_mask, test_mask = loso.get_train_val_split(held)
        n_train = int(train_mask.sum())
        n_test = int(test_mask.sum())
        if n_test < 10:
            log.warning("  Skipping %s: n_test=%d < 10", held, n_test)
            continue

        # Sanity: train and test are disjoint
        assert not (train_mask & test_mask).any(), "Train/test overlap!"

        y_tr = y[train_mask]
        y_te = y[test_mask]

        log.info("─" * 70)
        log.info("Fold: %-25s  n_train=%4d  n_test=%4d", held, n_train, n_test)
        t_fold = time.time()

        # ─── Cell 1: Cached PCL-AE (λ=BEST_LAMBDA_PROP, full-data trained) ───────
        Z_tr = z_pcl_cached[train_mask]
        Z_te = z_pcl_cached[test_mask]
        r2_1, mae_1, _ = xgb_predict(Z_tr, y_tr, Z_te, y_te)
        rows.append({
            "substrate": held, "cell": "PCL-AE_cached",
            "cached": True, "lambda_value": LAMBDA_PROP,
            "n_train": n_train, "n_test": n_test,
            "r2": r2_1, "mae": mae_1,
        })
        log.info("  Cell 1 (PCL-AE cached,     λ=%g)  R²=%+.4f  MAE=%.4f", LAMBDA_PROP, r2_1, mae_1)

        # ─── Cell 2: Cached Standard AE (λ = 0, full-data trained) ────
        Z_tr = z_std_cached[train_mask]
        Z_te = z_std_cached[test_mask]
        r2_2, mae_2, _ = xgb_predict(Z_tr, y_tr, Z_te, y_te)
        rows.append({
            "substrate": held, "cell": "StdAE_cached",
            "cached": True, "lambda_value": 0,
            "n_train": n_train, "n_test": n_test,
            "r2": r2_2, "mae": mae_2,
        })
        log.info("  Cell 2 (StdAE  cached,     λ=  0)  R²=%+.4f  MAE=%.4f", r2_2, mae_2)

        # ─── Cell 3: Per-fold PCL-AE (λ=BEST_LAMBDA_PROP, retrained on train) ──
        t0 = time.time()
        Xd_tr, Xd_te = fold_standardize(X_drfp[train_mask], X_drfp[test_mask])  # train-fold stats only
        m_pcl = train_pcl_ae_model(
            Xd_tr, y_tr,
            lambda_prop=LAMBDA_PROP, epochs=epochs, seed=SEED,
        )
        Z_tr_pcl = encode_with_model(m_pcl, Xd_tr)
        Z_te_pcl = encode_with_model(m_pcl, Xd_te)
        r2_3, mae_3, _ = xgb_predict(Z_tr_pcl, y_tr, Z_te_pcl, y_te)
        rows.append({
            "substrate": held, "cell": "PCL-AE_perfold",
            "cached": False, "lambda_value": LAMBDA_PROP,
            "n_train": n_train, "n_test": n_test,
            "r2": r2_3, "mae": mae_3,
        })
        log.info("  Cell 3 (PCL-AE per-fold,  λ=%g)  R²=%+.4f  MAE=%.4f  (%.1fs)",
                 LAMBDA_PROP, r2_3, mae_3, time.time() - t0)

        # ─── Cell 4: Per-fold Standard AE (λ = 0, retrained on train)
        t0 = time.time()
        m_std = train_pcl_ae_model(
            Xd_tr, None,   # no property supervision; same fold-standardised input as Cell 3
            lambda_prop=0.0, epochs=epochs, seed=SEED,
        )
        Z_tr_std = encode_with_model(m_std, Xd_tr)
        Z_te_std = encode_with_model(m_std, Xd_te)
        r2_4, mae_4, _ = xgb_predict(Z_tr_std, y_tr, Z_te_std, y_te)
        rows.append({
            "substrate": held, "cell": "StdAE_perfold",
            "cached": False, "lambda_value": 0,
            "n_train": n_train, "n_test": n_test,
            "r2": r2_4, "mae": mae_4,
        })
        log.info("  Cell 4 (StdAE  per-fold,  λ=  0)  R²=%+.4f  MAE=%.4f  (%.1fs)",
                 r2_4, mae_4, time.time() - t0)

        # Pairwise gaps for this fold
        log.info("  Δ honest (Cell3-Cell4)   = %+.4f   <-- property supervision gain",
                 r2_3 - r2_4)
        log.info("  Δ leakage PCL-AE (C1-C3) = %+.4f", r2_1 - r2_3)
        log.info("  Δ leakage StdAE  (C2-C4) = %+.4f", r2_2 - r2_4)
        log.info("  Fold total: %.1fs", time.time() - t_fold)

    return rows


# ═════════════════════════════════════════════════════════════════════════════
# Aggregation
# ═════════════════════════════════════════════════════════════════════════════
def aggregate(rows: list[dict]) -> pd.DataFrame:
    """Per-cell mean / std R² and MAE (rows = cells)."""
    df = pd.DataFrame(rows)
    summary = (
        df.groupby("cell")
          .agg(
              cached=("cached", "first"),
              lambda_value=("lambda_value", "first"),
              mean_r2=("r2", "mean"),
              std_r2=("r2", "std"),
              mean_mae=("mae", "mean"),
              std_mae=("mae", "std"),
              n_folds=("r2", "size"),
          )
          .reset_index()
    )
    return summary


def make_report(rows: list[dict], summary: pd.DataFrame) -> str:
    """Build a human-readable report block."""
    lines = []
    lines.append("=" * 78)
    lines.append("  Task C (revised) — PCL-AE vs Standard AE: 2×2 fair comparison")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Cells:")
    lines.append(f"  Cell 1: PCL-AE (λ={LAMBDA_PROP:g})  CACHED latent  (full-data trained)  [paper practice]")
    lines.append("  Cell 2: StdAE  (λ=  0)  CACHED latent  (full-data trained)  [no-supervision baseline]")
    lines.append(f"  Cell 3: PCL-AE (λ={LAMBDA_PROP:g})  PER-FOLD retrain  (train-only)       [HONEST paper claim]")
    lines.append("  Cell 4: StdAE  (λ=  0)  PER-FOLD retrain  (train-only)       [HONEST baseline]")
    lines.append("")
    lines.append("Per-substrate R² (rows = fold, columns = cell):")
    lines.append("-" * 78)
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="substrate", columns="cell", values="r2")
    cols = ["PCL-AE_cached", "StdAE_cached", "PCL-AE_perfold", "StdAE_perfold"]
    cols = [c for c in cols if c in pivot.columns]
    pivot = pivot[cols]
    lines.append("  " + pivot.round(4).to_string().replace("\n", "\n  "))
    lines.append("")
    lines.append("-" * 78)
    lines.append("Aggregate (mean ± std over folds):")
    lines.append("-" * 78)
    lines.append("  " + summary[["cell", "cached", "lambda_value",
                              "mean_r2", "std_r2", "mean_mae"]]
                 .round(4).to_string(index=False).replace("\n", "\n  "))
    lines.append("")
    lines.append("-" * 78)
    lines.append("Key contrasts:")
    lines.append("-" * 78)

    def _r2(cell: str) -> float:
        return float(summary.loc[summary["cell"] == cell, "mean_r2"].iloc[0])

    r2_1, r2_2, r2_3, r2_4 = _r2("PCL-AE_cached"), _r2("StdAE_cached"), \
                              _r2("PCL-AE_perfold"), _r2("StdAE_perfold")
    honest_gain = r2_3 - r2_4
    cached_gain = r2_1 - r2_2
    leak_pcl = r2_1 - r2_3
    leak_std = r2_2 - r2_4

    lines.append(f"  Cached   gain (PCL-AE over StdAE)   = {cached_gain:+.4f}   "
                 "[Cell 1 − Cell 2]")
    lines.append(f"  Per-fold gain (PCL-AE over StdAE)   = {honest_gain:+.4f}   "
                 "[Cell 3 − Cell 4]   <-- HONEST property-supervision gain")
    lines.append(f"  Leakage of PCL-AE (cached − per-fold) = {leak_pcl:+.4f}   "
                 "[Cell 1 − Cell 3]")
    lines.append(f"  Leakage of StdAE  (cached − per-fold) = {leak_std:+.4f}   "
                 "[Cell 2 − Cell 4]")
    lines.append("")
    lines.append("Interpretation:")
    lines.append("  • If Cell 3 > Cell 4, property supervision provides REAL value")
    lines.append("    beyond what standard reconstruction can achieve.")
    lines.append("  • If Cell 1 − Cell 2 (cached gain) >> Cell 3 − Cell 4 (honest gain),")
    lines.append("    the paper's headline R² was inflated by latent leakage.")
    lines.append("=" * 78)
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=f"2×2 fair comparison of PCL-AE (λ={LAMBDA_PROP:g}) vs Standard AE (λ=0), "
                    "both in cached and per-fold regimes.",
    )
    p.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS,
        help=f"Per-fold AE training epochs (default {DEFAULT_EPOCHS}).",
    )
    p.add_argument(
        "--cached-epochs", type=int, default=PCL_AE_EPOCHS,
        help=f"Epochs for the full-data cached AEs (default {PCL_AE_EPOCHS}).",
    )
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    log.info("=" * 78)
    log.info("  Task C (revised) — 2×2 PCL-AE vs Standard AE fair comparison")
    log.info("  device=%s   per_fold_epochs=%d   cached_epochs=%d",
             DEVICE, args.epochs, args.cached_epochs)
    log.info("  latent_dim=%d   lambda_prop(Paper)=%s",
             LATENT_DIM, LAMBDA_PROP)
    log.info("  XGB params: %s", XGB_PARAMS)
    log.info("=" * 78)

    t_start = time.time()

    # ---- Data ----
    df, X_drfp = load_data()
    y = (df["yield (%)"].to_numpy(dtype=np.float32) / 100.0)

    # ---- Cached PCL-AE latent (already exists on disk) ----
    log.info("Loading cached PCL latent from %s ...", PCL_LATENT_NPY)
    z_pcl_cached = load_cached_pcl_latent(df)
    log.info("  z_pcl_cached shape: %s", z_pcl_cached.shape)

    # ---- Cached Standard AE latent (must train once) ----
    std_cached_path = OUT_DIR / "std_ae_cached_latent.npy"
    std_meta_path = OUT_DIR / "std_ae_cached_latent.meta.json"
    expected_meta = {"n_rows": int(len(df)), "epochs": int(args.cached_epochs),
                     "latent_dim": int(BEST_LATENT_DIM), "seed": int(SEED)}
    reuse = False
    if std_cached_path.exists() and std_meta_path.exists():
        try:
            reuse = json.loads(std_meta_path.read_text(encoding="utf-8")) == expected_meta
        except (OSError, ValueError):
            reuse = False
        if reuse:
            z_std_cached = np.load(std_cached_path).astype(np.float32)
            reuse = z_std_cached.shape == (len(df), BEST_LATENT_DIM)
    if not reuse and std_cached_path.exists():
        log.warning("Cached Standard AE latent does not match the current data/budget %s; "
                    "retraining.", expected_meta)
    if reuse:
        log.info("Loading cached Standard AE latent from %s ...", std_cached_path)
    else:
        log.info("Training Standard AE (λ=0) on FULL data with %d epochs ...",
                 args.cached_epochs)
        t0 = time.time()
        X_drfp_global = global_standardize(X_drfp)   # transductive by design (cached arm)
        m_std_full = train_pcl_ae_model(
            X_drfp_global, None,
            lambda_prop=0.0, epochs=args.cached_epochs, seed=SEED,
        )
        z_std_cached = encode_with_model(m_std_full, X_drfp_global)
        np.save(std_cached_path, z_std_cached)
        std_meta_path.write_text(json.dumps(expected_meta), encoding="utf-8")
        log.info("  done in %.1fs — saved %s  shape=%s",
                 time.time() - t0, std_cached_path, z_std_cached.shape)

    # ---- 2×2 grid ----
    rows = run_fair_comparison(
        df, X_drfp, y,
        z_pcl_cached=z_pcl_cached,
        z_std_cached=z_std_cached,
        epochs=args.epochs,
    )
    summary = aggregate(rows)

    # ---- Persist ----
    csv_path = OUT_DIR / "fair_comparison.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    log.info("Saved per-fold CSV: %s", csv_path)

    summary_path = OUT_DIR / "summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    log.info("Saved summary CSV:  %s", summary_path)

    json_path = OUT_DIR / "fair_comparison.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "per_fold_epochs": args.epochs,
                "cached_epochs": args.cached_epochs,
                "latent_dim": LATENT_DIM,
                "lambda_prop": LAMBDA_PROP,
                "seed": SEED,
                "device": str(DEVICE),
                "xgb_params": XGB_PARAMS,
            },
            "per_fold": rows,
            "summary": summary.to_dict(orient="records"),
        }, f, indent=2, ensure_ascii=False)
    log.info("Saved JSON:         %s", json_path)

    report = make_report(rows, summary)
    report_path = OUT_DIR / "report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    log.info("Saved report:       %s", report_path)

    print(report)
    log.info("Total wall-clock: %.1fs", time.time() - t_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
