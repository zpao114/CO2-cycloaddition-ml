# -*- coding: utf-8 -*-
"""
honest_groupkfold_ablation.py
=============================
Task G — GroupKFold HONEST ablation: measures the leakage of cached
PCL-AE latent in the §3.1 GroupKFold number.

Background
----------
The cached GroupKFold benchmark is computed by
`generate_si_s3_benchmark_full_v3_1.py` [2/6], which trains a single PCL-AE on
ALL rows and then re-uses the resulting 128-D latent across every GroupKFold
fold.  This is the same caching pattern whose LOSO effect is measured in
`pcl_ae_fair_comparison_multiseed.py` (the authoritative Delta_protocol).
The grouping key here is the catalyst system type, so this script is a
second-split check of the cached-vs-honest gap (catalyst-type holdout, not a
cross-substrate test); the gap need not match the LOSO one.

This script replicates the cached GroupKFold protocol EXACTLY (same
group key, same n_splits, same models, same seeds), but replaces the
cached latent with a **per-fold encoder** retrained on the train
fold only.  The 5-seed audit uses seeds (42, 2024, 7, 9998, 7777) with
sample standard deviation (ddof=1) for honest uncertainty quantification.

Outputs
-------
results_honest_groupkfold/
    honest_groupkfold_per_fold.csv     per-(seed, fold, model) records
    honest_vs_cached_comparison.csv    model × seed summary + gap
    honest_groupkfold_summary.csv      per-model 5-seed mean/std
    honest_groupkfold_per_fold_stats.csv  per-fold-group diagnostics
    report.md                          human-readable narrative

Runtime
-------
~ 60-90 min on a single CPU (5 seeds × 5 folds × 4 models × 2× AE
retraining per cached feature).

Usage
-----
    python honest_groupkfold_ablation.py
    python honest_groupkfold_ablation.py --epochs 60   # faster smoke test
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
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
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
from eval_protocol.features import (  # noqa: E402
    NUMERIC_FEATURE_COLS, ImputeScaleModel, fold_standardize, select_numeric_features,
)
from eval_protocol.nets import (PropertyCoLearningAE,  # noqa: E402
                                train_pcl_ae_model as _canonical_train_pcl)
from utils_rxn import read_drfp                        # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_CSV = PROJECT_ROOT / "results" / "results_cho_diagnostic" / "co2_drfp_xtb_extended.csv"
CACHED_GKF_CSV = PROJECT_ROOT / "results" / "results_si" / "groupkfold_v3_full_results.csv"
OUT_DIR = PROJECT_ROOT / "results_honest_groupkfold"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants — mirror cached protocol byte-for-byte
# ---------------------------------------------------------------------------
LATENT_DIM = int(BEST_LATENT_DIM)        # 128
LAMBDA_PROP = float(BEST_LAMBDA_PROP)    # from config.py
SEEDS = (42, 2024, 7, 9998, 7777)  # 5-seed: extended audit (2 new seeds)
DEFAULT_PER_FOLD_EPOCHS = PCL_AE_EPOCHS  # per-fold AE training
DEFAULT_CACHED_EPOCHS = PCL_AE_EPOCHS     # full-data AE training
N_SPLITS = 5                             # GroupKFold n_splits
CATALYST_GROUPS = [
    "ionic_liquid", "metal_halide", "mixed_system",
    "organic_base", "unknown",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tree-model hyperparameters — same as the cached protocol (build_model)
# Note: cached uses max_depth=4 (paper's conservative XGB) and
# n_estimators=400; we keep these exactly so any drop is not from a
# different model spec.
TREE_PARAMS = {
    "XGB": dict(
        n_estimators=400, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        min_child_weight=5, random_state=None, n_jobs=4, verbosity=0,
    ),
    "LGBM": dict(
        n_estimators=400, num_leaves=15, learning_rate=0.05,
        min_child_samples=20, reg_lambda=2.0,
        random_state=None, n_jobs=4, verbosity=-1,
    ),
    "RF": dict(
        n_estimators=500, max_depth=12, min_samples_leaf=10,
        random_state=None, n_jobs=4,
    ),
}

MODELS = ("XGB", "LGBM", "RF", "ConcatMLP")


# ═════════════════════════════════════════════════════════════════════════════
# Logging
# ═════════════════════════════════════════════════════════════════════════════
def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S", stream=sys.stderr, force=True,
    )


log = logging.getLogger("honest_gkf")


# ═════════════════════════════════════════════════════════════════════════════
# Reproducibility
# ═════════════════════════════════════════════════════════════════════════════
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═════════════════════════════════════════════════════════════════════════════
# Data loading
# ═════════════════════════════════════════════════════════════════════════════
def load_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray,
                         list[str]]:
    """Load CSV + DRFP + xTB + (cached) PCL-AE latent.

    Mirrors generate_si_s3_benchmark_full_v3_1.py [1/6] loading.

    Returns
    -------
    df : DataFrame            filtered to extraction_status==valid &
                               yield>0
    X_drfp : (n, 2048) float32  RAW DRFP rows (scaled per fold)
    X_num :  (n, num_cols) float64  xTB + condition block, NaN preserved
    num_cols : list[str]      names of X_num columns
    """
    log.info("Loading data from %s ...", DATA_CSV)
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
    df = df[df["extraction_status"] == "valid"].copy()
    df = df.dropna(subset=["yield (%)"])
    df = df[df["yield (%)"] > 0].reset_index(drop=True)
    log.info("  valid + yield>0 rows: %d", len(df))

    # ---- DRFP decoding (same as pcl_ae_fair_comparison) ----
    log.info("Decoding DRFP ...")
    arr = []
    for s in df["drfp"]:
        fp = read_drfp(s)
        if fp is None or fp.size == 0:
            arr.append(np.zeros(2048, dtype=np.float32))
        else:
            arr.append(fp.astype(np.float32))
    X_drfp = np.stack(arr).astype(np.float32)
    # DRFP is returned RAW.  Standardisation is fitted on each training fold
    # (eval_protocol.features.fold_standardize); a full-table fit lets test-row
    # statistics shape the encoder input.
    log.info("  DRFP shape: %s (raw, un-standardised)", X_drfp.shape)

    # ---- xTB / condition numeric block (same num_cols selection as v3_1) ----
    # Explicit column list; NaN is KEPT here and imputed with training-fold
    # medians inside ImputeScaleModel (unused catalyst-loading slots -> 0).
    num_cols = list(NUMERIC_FEATURE_COLS)
    X_num = select_numeric_features(df, num_cols).to_numpy(dtype=np.float64)
    log.info("  X_num shape: %s   (%d cols)", X_num.shape, len(num_cols))

    # ---- y normalised ----
    y = df["yield (%)"].to_numpy(dtype=np.float32) / 100.0
    df["_y_norm"] = y

    # ---- catalyst group labels (same grouping as the cached protocol) ----
    if "catalyst_system_type" not in df.columns:
        raise ValueError("catalyst_system_type column missing")
    cats = df["catalyst_system_type"].fillna("unknown").astype(str).to_numpy()
    return df, X_drfp, X_num, num_cols, cats


def load_cached_pcl_latent(df: pd.DataFrame) -> np.ndarray:
    """Slice cached PCL latent to match df row order (via row_id.csv)."""
    pcl_path = PROJECT_ROOT / "results_pcl_ae" / "pcl_ae_latent.npy"
    rid_path = PROJECT_ROOT / "results_pcl_ae" / "row_id.csv"
    z_all = np.load(pcl_path).astype(np.float64)
    pcl_rid = pd.read_csv(rid_path)["row_id"].tolist()
    pcl_idx_map = pd.DataFrame({"row_id": pcl_rid,
                                "z_idx": range(len(pcl_rid))})
    merged = df.merge(pcl_idx_map, on="row_id", how="left")
    assert merged["z_idx"].notna().all(), \
        "Some rows missing from pcl_ae_latent.npy"
    return z_all[merged["z_idx"].values.astype(int)].astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# Per-fold PCL-AE encoder training
# ═════════════════════════════════════════════════════════════════════════════
def train_pcl_ae_fold(
    X: np.ndarray,
    y: np.ndarray,
    latent_dim: int = LATENT_DIM,
    lambda_prop: float = LAMBDA_PROP,
    batch_size: int = 128,
    lr: float = 1e-3,
    epochs: int = DEFAULT_PER_FOLD_EPOCHS,
    seed: int = 42,
) -> PropertyCoLearningAE:
    """Thin wrapper over ``eval_protocol.nets.train_pcl_ae_model`` (single canonical
    trainer).  Global RNGs are seeded here exactly as the legacy copy did, so the
    random stream is unchanged.  ``lambda_prop`` is written to ``model.lambda_prop_``."""
    set_seed(seed)
    return _canonical_train_pcl(X, y, latent_dim, float(lambda_prop), epochs, batch_size,
                                lr, 10.0, seed=None, device=DEVICE)


def encode(model: PropertyCoLearningAE, X: np.ndarray) -> np.ndarray:
    """Encode X through a (frozen, eval-mode) PCL-AE encoder."""
    model.eval()
    with torch.no_grad():
        z = model.encode(torch.FloatTensor(X).to(DEVICE)).cpu().numpy()
    return z.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# ConcatMLP — same architecture as the cached protocol, with parameter `seed`
# ═════════════════════════════════════════════════════════════════════════════
# NOTE: despite the historical name this is the *concatenation MLP* variant (no Conv1d branch).
# It is NOT eval_protocol.models.DualBranchANN. Result files and figures use the label "ConcatMLP"
# (renamed from the historical "DualBranchANN"); see eval_protocol/models.py::ConcatMLP.
class ConcatMLPANN:
    """Dual-branch ANN: concat(DRFP, xTB) -> MLP -> 1 sigmoid output.

    Mirrors generate_si_s3_benchmark_full_v3_1.py DualBranchANN class but
    uses a constructor seed so multi-seed averaging is deterministic.
    """

    def __init__(self, n_features: int, seed: int = 42):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = torch.device(DEVICE)
        self.net = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        ).to(self.device)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray):
        Xt = torch.from_numpy(X_tr).float().to(self.device)
        yt = torch.from_numpy(y_tr.reshape(-1, 1)).float().to(self.device)
        opt = torch.optim.Adam(self.net.parameters(),
                               lr=1e-3, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        self.net.train()
        n = len(yt)
        bs = 64
        for _ in range(60):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                pred = self.net(Xt[idx])
                loss = loss_fn(pred, yt[idx])
                loss.backward()
                opt.step()
        return self

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(X_te).float().to(self.device))
        return out.cpu().numpy().flatten()


# ═════════════════════════════════════════════════════════════════════════════
# Model builder (same settings as the cached protocol)
# ═════════════════════════════════════════════════════════════════════════════
def build_model(name: str, seed: int, n_features: int):
    if name in ("XGB", "LGBM", "RF"):
        params = {k: v for k, v in TREE_PARAMS[name].items()}
        params["random_state"] = seed
        if name == "XGB":
            return xgb.XGBRegressor(**params)
        if name == "LGBM":
            return lgb.LGBMRegressor(**params)
        return RandomForestRegressor(**params)
    if name == "ConcatMLP":
        return ConcatMLPANN(n_features=n_features, seed=seed)
    raise ValueError(name)


class ScaledModel:
    """Fit a StandardScaler on train, transform train+test, then fit model."""

    def __init__(self, model):
        self.model = model

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray):
        self.sc = StandardScaler()
        Xs = self.sc.fit_transform(X_tr).astype(np.float64)
        self.model.fit(Xs, y_tr)
        return self

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        Xs = self.sc.transform(X_te).astype(np.float64)
        return self.model.predict(Xs)


def evaluate(model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    pred = np.clip(model.predict(X_te), 0.0, 1.0)
    r2 = r2_score(y_te, pred)
    mae = mean_absolute_error(y_te, pred)
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    return r2, mae, rmse, pred


# ═════════════════════════════════════════════════════════════════════════════
# GroupKFold split — identical to the cached protocol
# ═════════════════════════════════════════════════════════════════════════════
def make_gkf_splits(cats: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reproduce the GroupKFold split used for the cached arm.

        gkf_groups = np.array([f"{c}_{seed}" for c in groups_cat])
        gkf = GroupKFold(n_splits=5)
    """
    gkf_groups = np.array([f"{c}_{seed}" for c in cats])
    gkf = GroupKFold(n_splits=N_SPLITS)
    folds = list(gkf.split(np.zeros(len(cats)),
                           np.zeros(len(cats)), groups=gkf_groups))
    return folds


# ═════════════════════════════════════════════════════════════════════════════
# Cached baseline loader
# ═════════════════════════════════════════════════════════════════════════════
def load_cached_baseline() -> pd.DataFrame:
    """Load the cached GroupKFold CSV; aggregate per (model, seed) to R² mean."""
    if not CACHED_GKF_CSV.exists():
        log.warning("  Cached CSV missing: %s  (gap will be NaN)",
                    CACHED_GKF_CSV)
        return pd.DataFrame(columns=["model", "seed", "cached_r2_mean",
                                     "cached_mae_mean", "cached_rmse_mean"])
    df = pd.read_csv(CACHED_GKF_CSV)
    log.info("  loaded cached baseline: %d rows, models=%s",
             len(df), sorted(df["model"].unique().tolist()))
    return df


# ═════════════════════════════════════════════════════════════════════════════
# Honest sweep
# ═════════════════════════════════════════════════════════════════════════════
def run_honest_sweep(
    df: pd.DataFrame,
    X_drfp: np.ndarray,
    X_num: np.ndarray,
    cats: np.ndarray,
    y: np.ndarray,
    z_pcl_cached: np.ndarray,
    epochs: int,
    verbose: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Run 5-seed × 5-fold × 4-model honest GroupKFold.

    Returns
    -------
    per_seed_records : list[dict]   per-(seed, model) aggregates
                                     (mean r2/mae/rmse across 5 folds,
                                      std of fold r2, n_train, n_test)
    per_fold_records : list[dict]   per-(seed, fold, model) raw records
    """
    per_seed_records: list[dict] = []
    per_fold_records: list[dict] = []

    t_start = time.time()
    for seed in SEEDS:
        log.info("=" * 70)
        log.info("  SEED = %d", seed)
        log.info("=" * 70)

        set_seed(seed)
        np.random.seed(seed)

        folds = make_gkf_splits(cats, seed)
        # Identify held-out catalyst per fold
        for fold_i, (tr, te) in enumerate(folds):
            held_cats = sorted(set(cats[te].tolist()))
            log.info("─" * 70)
            log.info("  seed=%d fold=%d  held-out catalysts=%s   "
                     "n_train=%d  n_test=%d",
                     seed, fold_i, held_cats, len(tr), len(te))

            if len(np.unique(y[te])) < 2 or len(te) < 5:
                log.warning("    skipping fold (insufficient variance)")
                continue

            # Per-fold DRFP standardisation + PCL-AE encoder (HONEST — never sees test rows)
            Xd_tr, Xd_te = fold_standardize(X_drfp[tr], X_drfp[te])
            t0 = time.time()
            encoder = train_pcl_ae_fold(
                Xd_tr, y[tr],
                lambda_prop=LAMBDA_PROP,
                epochs=epochs, seed=seed,
            )
            Z_tr_honest = encode(encoder, Xd_tr)
            Z_te_honest = encode(encoder, Xd_te)
            log.info("  per-fold PCL-AE trained in %.1fs  "
                     "(Z_tr=%s, Z_te=%s)",
                     time.time() - t0, Z_tr_honest.shape, Z_te_honest.shape)

            # Assemble F2 (PCL-AE) feature matrix — same concatenation as the cached arm
            X_tr_honest = np.hstack([X_num[tr], Z_tr_honest])
            X_te_honest = np.hstack([X_num[te], Z_te_honest])

            # Cached feature matrix — for the gap analysis on the same fold
            X_tr_cached = np.hstack([X_num[tr], z_pcl_cached[tr]])
            X_te_cached = np.hstack([X_num[te], z_pcl_cached[te]])

            for model_name in MODELS:
                # ---- HONEST ----
                try:
                    m_h = ImputeScaleModel(build_model(model_name, seed,
                                                       X_tr_honest.shape[1]),
                                           n_num=X_num.shape[1], columns=NUMERIC_FEATURE_COLS)
                    r2_h, mae_h, rmse_h, _ = evaluate(
                        m_h, X_tr_honest, y[tr], X_te_honest, y[te])
                except Exception as exc:
                    log.error("  ! honest %s seed=%d fold=%d: %s",
                              model_name, seed, fold_i, exc)
                    continue

                # ---- CACHED ----
                try:
                    m_c = ImputeScaleModel(build_model(model_name, seed,
                                                       X_tr_cached.shape[1]),
                                           n_num=X_num.shape[1], columns=NUMERIC_FEATURE_COLS)
                    r2_c, mae_c, rmse_c, _ = evaluate(
                        m_c, X_tr_cached, y[tr], X_te_cached, y[te])
                except Exception as exc:
                    log.warning("  ! cached %s seed=%d fold=%d: %s",
                                model_name, seed, fold_i, exc)
                    r2_c = mae_c = rmse_c = np.nan

                per_fold_records.append({
                    "seed": seed, "fold": fold_i,
                    "held_out_catalysts": ";".join(held_cats),
                    "model": model_name,
                    "n_train": int(len(tr)), "n_test": int(len(te)),
                    "honest_r2": r2_h, "honest_mae": mae_h, "honest_rmse": rmse_h,
                    "cached_r2": r2_c, "cached_mae": mae_c, "cached_rmse": rmse_c,
                    # same sign as Delta_protocol: frozen/cached - honest (positive = overestimate)
                    "delta_r2": r2_c - r2_h if np.isfinite(r2_c) else np.nan,
                })
                log.info("  %-13s honest_r2=%+.4f  cached_r2=%+.4f  "
                         "Δ=%+.4f",
                         model_name, r2_h, r2_c, r2_c - r2_h)

        # end fold loop
    # end seed loop

    # Aggregate per (seed, model)
    pdf = pd.DataFrame(per_fold_records)
    for seed in SEEDS:
        for model_name in MODELS:
            sub = pdf[(pdf["seed"] == seed) & (pdf["model"] == model_name)]
            if len(sub) == 0:
                continue
            per_seed_records.append({
                "seed": seed, "model": model_name, "n_folds": int(len(sub)),
                "honest_r2_mean": float(sub["honest_r2"].mean()),
                "honest_r2_std": float(sub["honest_r2"].std(ddof=1)),
                "honest_mae_mean": float(sub["honest_mae"].mean()),
                "honest_rmse_mean": float(sub["honest_rmse"].mean()),
                "cached_r2_mean": float(sub["cached_r2"].mean()),
                "cached_r2_std": float(sub["cached_r2"].std(ddof=1)),
                "cached_mae_mean": float(sub["cached_mae"].mean()),
                "cached_rmse_mean": float(sub["cached_rmse"].mean()),
                "delta_r2_mean": float((sub["cached_r2"] - sub["honest_r2"])
                                       .mean()),
            })

    log.info("=" * 70)
    log.info("  Sweep wall-clock: %.1fs (%.1f min)",
             time.time() - t_start, (time.time() - t_start) / 60.0)
    return per_seed_records, per_fold_records


# ═════════════════════════════════════════════════════════════════════════════
# Aggregation
# ═════════════════════════════════════════════════════════════════════════════
def make_summary(per_seed_records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(per_seed_records)
    if df.empty:
        return df
    rows = []
    for model_name in MODELS:
        sub = df[df["model"] == model_name]
        if len(sub) == 0:
            continue
        rows.append({
            "model": model_name,
            "n_seeds": int(len(sub)),
            "honest_r2_mean": float(sub["honest_r2_mean"].mean()),
            "honest_r2_std": float(sub["honest_r2_mean"].std(ddof=1)),
            "honest_mae_mean": float(sub["honest_mae_mean"].mean()),
            "honest_rmse_mean": float(sub["honest_rmse_mean"].mean()),
            "cached_r2_mean": float(sub["cached_r2_mean"].mean()),
            "cached_r2_std": float(sub["cached_r2_mean"].std(ddof=1)),
            "cached_mae_mean": float(sub["cached_mae_mean"].mean()),
            "cached_rmse_mean": float(sub["cached_rmse_mean"].mean()),
            "delta_r2_mean": float(sub["delta_r2_mean"].mean()),
            "delta_r2_std": float(sub["delta_r2_mean"].std(ddof=1)),
        })
    return pd.DataFrame(rows)


def make_per_fold_stats(per_fold_records: list[dict]) -> pd.DataFrame:
    """Average per-fold (catalyst-held-out) honest vs cached R²."""
    df = pd.DataFrame(per_fold_records)
    if df.empty:
        return df
    rows = []
    for fold_key, sub in df.groupby("held_out_catalysts"):
        rows.append({
            "held_out_catalysts": fold_key,
            # one fold = one catalyst class, so this counts seeds x models
            "n_seed_x_model": int(len(sub)),
            "honest_r2_mean": float(sub["honest_r2"].mean()),
            "honest_r2_std": float(sub["honest_r2"].std(ddof=1)),
            "cached_r2_mean": float(sub["cached_r2"].mean()),
            "cached_r2_std": float(sub["cached_r2"].std(ddof=1)),
            "delta_r2_mean": float((sub["cached_r2"] - sub["honest_r2"])
                                   .mean()),
        })
    return pd.DataFrame(rows).sort_values("held_out_catalysts").reset_index(
        drop=True)


# ═════════════════════════════════════════════════════════════════════════════
# Markdown report
# ═════════════════════════════════════════════════════════════════════════════
def make_report(summary: pd.DataFrame,
                per_seed: pd.DataFrame,
                per_fold_stats: pd.DataFrame,
                epochs: int) -> str:
    L = []
    L.append("# GroupKFold HONEST ablation — report")
    L.append("")
    L.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"Per-fold AE training epochs: {epochs}")
    L.append(f"Seeds: {list(SEEDS)}")
    L.append(f"Catalyst group column: `catalyst_system_type` "
             f"({len(CATALYST_GROUPS)} categories)")
    L.append(f"Split protocol: `GroupKFold(n_splits={N_SPLITS})` with "
             f"`groups = f\"{{c}}_{{seed}}\"` (byte-for-byte replica of "
             f"`generate_si_s3_benchmark_full_v3_1.py` §5)")
    L.append("")
    L.append("## 1. Why this experiment")
    L.append("")
    L.append("The cached GroupKFold benchmark trains the PCL-AE encoder on ALL "
             "rows once, then reuses the resulting 128-D latent across every "
             "GroupKFold fold.  This is the same caching pattern whose LOSO "
             "effect is measured in `pcl_ae_fair_comparison_multiseed.py` "
             "(authoritative Delta_protocol).  This script runs the "
             "GroupKFold protocol **honestly**: a fresh PCL-AE encoder "
             "is trained on the train fold only, for every fold.  The "
             "grouping key is the catalyst system type, so this is a "
             "second-split check of the cached-vs-honest gap (catalyst-type "
             "holdout, not a cross-substrate claim); the gap need not match "
             "the LOSO one.")
    L.append("")
    L.append("## 2. Per-(seed, model) sweep")
    L.append("")
    if not per_seed.empty:
        cols = ["seed", "model", "n_folds",
                "honest_r2_mean", "cached_r2_mean", "delta_r2_mean"]
        L.append("| " + " | ".join(cols) + " |")
        L.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in per_seed.iterrows():
            L.append(
                f"| {int(r['seed'])} | {r['model']} | {int(r['n_folds'])} "
                f"| {r['honest_r2_mean']:+.4f} "
                f"| {r['cached_r2_mean']:+.4f} "
                f"| {r['delta_r2_mean']:+.4f} |"
            )
    L.append("")
    L.append("## 3. N-seed mean comparison (headline)")
    L.append("")
    if not summary.empty:
        cols = ["model", "n_seeds",
                "honest_r2_mean", "honest_r2_std",
                "cached_r2_mean", "cached_r2_std",
                "delta_r2_mean"]
        L.append("| " + " | ".join(cols) + " |")
        L.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in summary.iterrows():
            L.append(
                f"| {r['model']} | {int(r['n_seeds'])} "
                f"| {r['honest_r2_mean']:+.4f} "
                f"± {r['honest_r2_std']:.4f} "
                f"| {r['cached_r2_mean']:+.4f} "
                f"± {r['cached_r2_std']:.4f} "
                f"| {r['delta_r2_mean']:+.4f} |"
            )
    L.append("")
    L.append("## 4. Per-fold (catalyst-held-out) diagnostics")
    L.append("")
    if not per_fold_stats.empty:
        L.append("| held-out catalysts | n(seed×model) "
                 "| honest R² (mean ± std) "
                 "| cached R² (mean ± std) "
                 "| Δ R² (cached − honest) |")
        L.append("|" + "|".join(["---"] * 5) + "|")
        for _, r in per_fold_stats.iterrows():
            L.append(
                f"| {r['held_out_catalysts']} "
                f"| {int(r['n_seed_x_model'])} "
                f"| {r['honest_r2_mean']:+.4f} ± {r['honest_r2_std']:.4f} "
                f"| {r['cached_r2_mean']:+.4f} ± {r['cached_r2_std']:.4f} "
                f"| {r['delta_r2_mean']:+.4f} |"
            )
    L.append("")
    L.append("## 5. Interpretation")
    L.append("")
    L.append("**PAIRED comparison.** Every honest/cached R² in §3 is on the "
             "**same fold with the same seed**: the only difference between "
             "the two columns is whether the PCL-AE encoder saw all "
             "rows (cached) or only the train fold (honest).  The Δ column "
             "is therefore a per-fold leakage measurement, not a mean-of-"
             "means comparison.")
    L.append("")
    L.append(f"**Note on seed convention.** This script uses seeds = {list(SEEDS)}, "
             "aligned with `pcl_ae_fair_comparison_multiseed.py`.  The cached "
             "and honest arms share the same seeds and folds, so the "
             "**paired** gap is the quantity to quote.  GroupKFold by catalyst "
             "type is deterministic: the 5 folds are identical for every seed, so "
             "seeds vary only encoder / regressor initialisation, not the split.")
    L.append("")
    if not summary.empty:
        xgb_row = summary[summary["model"] == "XGB"]
        if not xgb_row.empty:
            honest_r2 = float(xgb_row["honest_r2_mean"].iloc[0])
            cached_r2 = float(xgb_row["cached_r2_mean"].iloc[0])
            gap = cached_r2 - honest_r2
            L.append(f"- **XGB headline**: cached R² = {cached_r2:+.4f}, "
                     f"honest R² = {honest_r2:+.4f}, "
                     f"paired gap (cached − honest) = {gap:+.4f}.")
            gaps = summary.set_index("model")["delta_r2_mean"]
            L.append("- **Paired Δ (cached − honest; positive = overestimate, same sign as "
                     "Δprotocol) per model**: "
                     + ", ".join(f"{m} {g:+.3f}" for m, g in gaps.items()) + ".")
            n_pos = int((gaps > 0).sum())
            if n_pos == 0:
                verdict = ("No model has cached R² above honest R²: GroupKFold by "
                           "catalyst type does not reproduce the LOSO inflation.")
            elif n_pos < len(gaps):
                verdict = (f"The gap is model-dependent: cached R² exceeds honest R² "
                           f"for {n_pos}/{len(gaps)} models and not for the others. "
                           "Quote the per-model values; do not describe GroupKFold as "
                           "a uniform replication of the LOSO inflation.")
            else:
                verdict = ("Cached R² exceeds honest R² for every model: the "
                           "GroupKFold cached number is an upper bound.")
            L.append(f"- {verdict}")
    L.append("")
    L.append("## 6. Reproducibility")
    L.append("")
    L.append("- Data: `results/results_cho_diagnostic/co2_drfp_xtb_extended.csv`")
    L.append("- Cached latent: `results_pcl_ae/pcl_ae_latent.npy`")
    L.append("- Cached baseline CSV: `results/results_si/groupkfold_v3_full_results.csv`")
    L.append(f"- This script: `src/analysis/honest_groupkfold_ablation.py`")
    L.append(f"- Per-fold AE: `PropertyCoLearningAE` from `eval_protocol/nets.py`")
    L.append(f"- λ_prop = {LAMBDA_PROP}, latent_dim = {LATENT_DIM}")
    L.append("")
    return "\n".join(L)


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Honest GroupKFold ablation: per-fold PCL-AE retraining "
                    "to measure latent leakage in the cached §3.1 number.",
    )
    p.add_argument(
        "--epochs", type=int, default=DEFAULT_PER_FOLD_EPOCHS,
        help=f"Per-fold AE training epochs (default {DEFAULT_PER_FOLD_EPOCHS}).",
    )
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    log.info("=" * 70)
    log.info("  Task G — GroupKFold HONEST ablation")
    log.info("  device=%s  per_fold_epochs=%d  seeds=%s",
             DEVICE, args.epochs, list(SEEDS))
    log.info("  latent_dim=%d  lambda_prop=%s", LATENT_DIM, LAMBDA_PROP)
    log.info("=" * 70)

    t_start = time.time()

    # ---- Data ----
    df, X_drfp, X_num, num_cols, cats = load_data()
    y = df["_y_norm"].to_numpy(dtype=np.float32)

    log.info("Catalyst system distribution:")
    log.info("\n%s", pd.Series(cats).value_counts().to_string())

    # ---- Cached baseline ----
    cached_baseline = load_cached_baseline()
    if not cached_baseline.empty:
        # Pre-flight reference only: the legacy CSV was run on seeds 0/1/2.
        # The cached arm written to the comparison table is refit in-process
        # on the same audit seeds as the honest arm (SEEDS above), so the two
        # columns of honest_vs_cached_comparison.csv are seed-matched.
        log.info("Legacy cached GroupKFold CSV (seeds 0/1/2), reference only "
                 "- the cached arm below is refit on the audit seeds (%s):",
                 CACHED_GKF_CSV.name)
        for model_name in MODELS:
            sub = cached_baseline[cached_baseline["model"] == model_name]
            if len(sub):
                log.info("  %-13s : %+.4f ± %.4f  (legacy CSV, 3 seeds)",
                         model_name, sub["r2_mean"].mean(),
                         sub["r2_mean"].std(ddof=1))

    # ---- Cached PCL latent (already exists on disk) ----
    log.info("Loading cached PCL latent ...")
    z_pcl_cached = load_cached_pcl_latent(df)
    log.info("  z_pcl_cached shape: %s", z_pcl_cached.shape)

    # ---- Run the sweep ----
    per_seed_records, per_fold_records = run_honest_sweep(
        df, X_drfp, X_num, cats, y, z_pcl_cached,
        epochs=args.epochs, verbose=args.verbose,
    )

    per_seed_df = pd.DataFrame(per_seed_records)
    per_fold_df = pd.DataFrame(per_fold_records)
    summary_df = make_summary(per_seed_records)
    per_fold_stats_df = make_per_fold_stats(per_fold_records)

    # ---- Persist ----
    per_fold_csv = OUT_DIR / "honest_groupkfold_per_fold.csv"
    per_fold_df.to_csv(per_fold_csv, index=False, encoding="utf-8-sig")
    log.info("Saved per-fold CSV: %s", per_fold_csv)

    per_seed_csv = OUT_DIR / "honest_groupkfold_per_seed.csv"
    per_seed_df.to_csv(per_seed_csv, index=False, encoding="utf-8-sig")
    log.info("Saved per-seed CSV: %s", per_seed_csv)

    summary_csv = OUT_DIR / "summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    log.info("Saved summary CSV:  %s", summary_csv)

    per_fold_stats_csv = OUT_DIR / "honest_groupkfold_per_fold_stats.csv"
    per_fold_stats_df.to_csv(per_fold_stats_csv, index=False,
                             encoding="utf-8-sig")
    log.info("Saved per-fold-stats CSV: %s", per_fold_stats_csv)

    # honest_vs_cached_comparison.csv - per-model summary + gap.  Both arms
    # are refit on the same 5 audit seeds (SEEDS); the legacy 3-seed cached
    # CSV is only printed as a pre-flight reference and does not enter this
    # table.  Columns follow the summary.csv layout, one row per model.
    comp_cols = ["model", "n_seeds",
                 "honest_r2_mean", "honest_r2_std",
                 "honest_mae_mean", "honest_rmse_mean",
                 "cached_r2_mean", "cached_r2_std",
                 "cached_mae_mean", "cached_rmse_mean",
                 "delta_r2_mean", "delta_r2_std"]
    comp_csv = OUT_DIR / "honest_vs_cached_comparison.csv"
    summary_df[comp_cols].to_csv(comp_csv, index=False, encoding="utf-8-sig")
    log.info("Saved comparison CSV: %s", comp_csv)

    # JSON for downstream consumers
    json_path = OUT_DIR / "honest_groupkfold.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "per_fold_epochs": args.epochs,
                "latent_dim": LATENT_DIM,
                "lambda_prop": LAMBDA_PROP,
                "seeds": list(SEEDS),
                "n_splits": N_SPLITS,
                "device": str(DEVICE),
                "tree_params": TREE_PARAMS,
            },
            "per_seed": per_seed_records,
            "per_fold": per_fold_records,
            "summary": summary_df.to_dict(orient="records"),
        }, f, indent=2, ensure_ascii=False)
    log.info("Saved JSON: %s", json_path)

    # Markdown report
    report_md = make_report(summary_df, per_seed_df,
                            per_fold_stats_df, args.epochs)
    report_path = OUT_DIR / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    log.info("Saved report: %s", report_path)

    # Console echo (use logging instead of print to avoid PowerShell I/O issues)
    log.info("=" * 70)
    log.info("  Report contents (see %s for full markdown):", report_path)
    log.info("=" * 70)
    for line in report_md.splitlines():
        log.info("  %s", line)

    log.info("Total wall-clock: %.1fs (%.1f min)",
             time.time() - t_start, (time.time() - t_start) / 60.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())