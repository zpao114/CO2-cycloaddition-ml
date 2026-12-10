# -*- coding: utf-8 -*-
"""201_ablation.py — DRFP variant ablation + λ (lambda) sweep + full benchmark.

Three-stage pipeline executed in a single run:

Stage 1 (DRFP variant ablation):
    - 4 DRFP variants (full / reactants / no_cats / no_sols) × XGBoost
    - → results_best_pipeline/drfp_ablation_meta.json
    - → results_best_pipeline/drfp_ablation_results.csv

Stage 2 (PCL-AE λ sweep on best DRFP variant):
    - λ ∈ {0, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 7, 10, 20, 50,
            75, 100, 150, 200} × 3 AE seeds × 5 folds
    - → results_lambda_ablation/lambda_results.csv  (consumed by src/config.py)
    - → results_lambda_ablation/lambda_results_raw.csv
    - → results_lambda_ablation/lambda_results.txt

Stage 3 (full benchmark with best DRFP variant + best λ):
    - Part A: DRFP reduction (raw / pca128 / pca256 / ae128 / ae256 / pcl128 / pcl256)
              × feature suffix × multiple models
    - Part B: XTB/Cond baselines (no DRFP)
    - Part C: OOF ensemble of XGB+LGBM+DualANN on 3 DRFP variants
    - Part D: NOT IMPLEMENTED (was a "HeckLit-style" diagnostic, intentionally removed
              because the underlying methodology is unclear and it was never executed.)
    - → results_best_pipeline/full_benchmark_results.csv

Usage
-----
    python 201_ablation.py                      # full run (~2.7h on CPU)
    python 201_ablation.py --stage 1            # only DRFP variant ablation (~2 min)
    python 201_ablation.py --stage 2            # only λ sweep (~2h)
    python 201_ablation.py --stage 3            # only full benchmark (~30 min)
    python 201_ablation.py --force              # overwrite existing outputs
    python 201_ablation.py --quick              # smoke test (tiny grid, fast)

Notes
-----
- Splits come from data_split.json (yield-stratified, 5-fold, seed=2026).
- The dual-branch ANN, PCL-AE, and StandardAE definitions are the **single source
  of truth** used by train_pcl_ae.py and other downstream scripts.  Do not move
  them to a shared module without updating those imports.
- All logging goes to the console via the logging module; no print-to-stdout
  brittleness, no Unicode mojibake.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import lightgbm as lgb
import xgboost as xgb

# --- project setup ----------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get(
    "CO2_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Force UTF-8 stdout (PowerShell default is GBK / cp936 on Windows)
if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    try:
        if hasattr(sys.stdout, "buffer"):
            sys.stdout = io.TextIOWrapper(
                sys.stdout.buffer,
                encoding="utf-8",
                errors="replace",
                line_buffering=not sys.stdout.isatty(),
            )
    except Exception:  # pragma: no cover
        pass
warnings.filterwarnings("ignore")

from utils_rxn import read_drfp                                  # noqa: E402
from eval_protocol.models import fit_predict_dual                # noqa: E402
from eval_protocol.benchmark import FoldReducer, cv_ensemble, cv_tree, cv_dual, part_a_rows  # noqa: E402
from eval_protocol.selection import nested_select, write_selection_meta  # noqa: E402
from eval_protocol.encoders import PCLAEEncoder  # noqa: E402
from eval_protocol.models import make_tree_model  # noqa: E402
from utils_features import require_cond_cols                     # noqa: E402
from src.config import BEST_LAMBDA_PROP as _CFG_BEST_LAMBDA     # noqa: E402
from src.data_split import (                                    # noqa: E402
    kfold_folds,
    load_manifest,
    split_iterator,
)
from src.paths import (                                         # noqa: E402
    DRFP_XTB_EXTENDED_CSV as DATA_EXTENDED,
)

# Output paths — kept consistent with orchestrator's -Output paths
# (run_pipeline_v2.ps1 L282: $ROOT\results_best_pipeline\full_benchmark_results.csv)
# NOT through src.paths because that uses RESULTS_DIR/ prefix.
ABLAT_OUT = PROJECT_ROOT / "results_best_pipeline"
LAMB_OUT  = PROJECT_ROOT / "results_lambda_ablation"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FOLDS = 5
LATENT_DIM = 128

DRFP_VARIANTS: Dict[str, Tuple[str, str]] = {
    "full":      ("drfp",         "DRFP_full"),
    "reactants": ("drfp React",   "DRFP_reactants"),
    "no_cats":   ("drfp wo cats", "DRFP_no_cats"),
    "no_sols":   ("drfp wo sols", "DRFP_no_sols"),
}

LAMBDAS: Tuple[float, ...] = (
    0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0,
    10.0, 20.0, 50.0, 75.0, 100.0, 150.0, 200.0,
)
AE_SEEDS: Tuple[int, ...] = (42, 2026, 7)
EPOCHS_STD_AE = 100
EPOCHS_PCL_AE = 150
EPOCHS_DUAL_ANN = 300


# ============================================================================
# Logging configuration
# ============================================================================
def configure_logging(verbose: bool = False) -> None:
    """Configure root logger to write to stderr at INFO/DEBUG level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )


log = logging.getLogger("ablation")


# ============================================================================
# Model definitions (single source of truth, used by train_pcl_ae.py)
# ============================================================================
from eval_protocol.nets import (StandardAE, PropertyCoLearningAE,  # noqa: E402,F401
                                train_standard_ae_model, train_pcl_ae_model, encode_with_model)
from eval_protocol.models import DualBranchANN  # noqa: E402,F401


def train_standard_ae(X, latent_dim, epochs=None, batch_size=128, lr=1e-3):
    """Latent of a reconstruction-only AE (thin wrapper over eval_protocol.nets).

    Used here only to compress the DRFP block (128 or 256 dimensions) inside the
    ablation.  This is *not* the paper's Standard-AE control arm: that arm is the
    PCL-AE network at ``lambda_prop=0.0`` (``encoders.StandardAEEncoder``), the
    same 150-epoch trainer used for the PCL-AE column of Table 1.
    """
    m = train_standard_ae_model(X, latent_dim, EPOCHS_STD_AE if epochs is None else epochs,
                                batch_size, lr)
    return encode_with_model(m, X)


def train_pcl_ae(X, y, latent_dim, lambda_prop, epochs=None, batch_size=128, lr=1e-3,
                 pos_weight=10.0, seed=42):
    """Latent of a PCL-AE; ``lambda_prop`` is mandatory (thin wrapper over eval_protocol.nets)."""
    m = train_pcl_ae_model(X, y, latent_dim, float(lambda_prop),
                           EPOCHS_PCL_AE if epochs is None else epochs,
                           batch_size, lr, pos_weight, seed)
    return encode_with_model(m, X)


# ============================================================================
# Data loading
# ============================================================================
def parse_drfp_col(series: pd.Series) -> np.ndarray:
    """Decode a DRFP string column to (n, 2048) float32 array."""
    arrs: List[np.ndarray] = []
    for fp_str in series:
        a = read_drfp(fp_str)
        if a is None or a.size == 0:
            arrs.append(np.zeros(2048, dtype=np.float32))
        else:
            arrs.append(a.astype(np.float32))
    return np.array(arrs)


def load_data(
    drfp_variant: str = "full",
    use_holdout_train: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load co2_drfp_xtb_extended.csv and split into DRFP / XTB / Cond / Inter / y.

    If ``use_holdout_train=True`` (default), restrict to the 85% holdout train
    pool from data_split.json so this script's 5-fold CV uses the SAME train
    pool as everywhere else.
    """
    log.info("[load_data] DRFP variant=%s  use_holdout_train=%s", drfp_variant, use_holdout_train)
    df = pd.read_csv(DATA_EXTENDED, encoding="utf-8-sig")
    df = df[df["extraction_status"] == "valid"].copy()
    df = df.dropna(subset=["yield (%)"])
    df = df[df["yield (%)"] > 0].reset_index(drop=True)

    if use_holdout_train:
        from src.data_split import select_train_pool
        df = select_train_pool(df, load_manifest())   # verifies row_id order + data hash
        log.info("[load_data] filtered to holdout train pool: %d rows (manifest verified)", len(df))

    col = DRFP_VARIANTS[drfp_variant][0]
    X_drfp = parse_drfp_col(df[col]).astype(np.float32)

    xtb_cols = [
        "sub_homo_eV", "sub_lumo_eV", "sub_gap_eV", "sub_dipole_D",
        "co2_homo_eV", "co2_lumo_eV", "co2_gap_eV",
        "cat_homo_eV", "cat_lumo_eV", "cat_gap_eV", "cat_dipole_D",
        "solv_homo_eV", "solv_lumo_eV", "solv_gap_eV",
        "delta_E_hl_cat_sub", "global_hardness", "nucleophilicity_index",
        "cat_homo_eV_min", "cat_lumo_eV_max", "cat_gap_eV_min",
        "cat_cation_homo_eV", "cat_cation_lumo_eV", "cat_cation_gap_eV",
        "cat_anion_homo_eV", "cat_anion_lumo_eV", "cat_anion_gap_eV",
        "cat_cation_dipole_D", "cat_anion_dipole_D",
        "activation_proxy", "charge_transfer_potential", "ion_pair_interaction",
        "electrophilicity_cat", "electrodonating_cat",
        "sub_cat_orbital_match", "gap_ratio", "hardness_ratio",
        "nucleophilicity_cat", "reaction_polarity", "co2_activation_proxy",
        "solv_cat_interaction", "solv_sub_interaction",
        "total_polarity_index", "dielectric_proxy",
    ]
    xtb_cols = [c for c in xtb_cols if c in df.columns]
    X_xtb = np.nan_to_num(df[xtb_cols].values.astype(np.float32), nan=0.0)

    cond_cols = require_cond_cols(df, include_loading=True)
    X_cond = np.nan_to_num(df[cond_cols].values.astype(np.float32), nan=0.0)

    ai_idx = xtb_cols.index("activation_proxy") if "activation_proxy" in xtb_cols else None
    tpi_idx = xtb_cols.index("total_polarity_index") if "total_polarity_index" in xtb_cols else None
    inter_parts: List[np.ndarray] = []
    if ai_idx is not None:
        inter_parts.append(X_cond[:, 0:1] * X_xtb[:, ai_idx:ai_idx + 1])
    if tpi_idx is not None:
        inter_parts.append(X_cond[:, 1:2] * X_xtb[:, tpi_idx:tpi_idx + 1])
    X_inter = (
        np.concatenate(inter_parts, axis=1).astype(np.float32)
        if inter_parts else np.zeros((len(df), 0), dtype=np.float32)
    )

    y = df["yield (%)"].values.astype(np.float32) / 100.0
    return X_drfp, X_xtb, X_cond, X_inter, y, df


# ============================================================================
# Training primitives
# ============================================================================


def get_tree_model(name: str, seed: int = 42):
    """Build a tree regressor by short name (``seed`` must vary across repeats)."""
    if name == "RF":
        return RandomForestRegressor(
            n_estimators=200, max_depth=20, min_samples_leaf=2,
            n_jobs=-1, random_state=seed,
        )
    if name == "XGB":
        return xgb.XGBRegressor(
            n_estimators=500, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", random_state=seed, verbosity=0,
        )
    if name == "LGBM":
        return lgb.LGBMRegressor(
            n_estimators=500, num_leaves=63, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_data_in_leaf=10,
            device="cpu", verbose=-1, random_state=seed,
        )
    raise ValueError(f"unknown tree model: {name!r}")


# ============================================================================
# Cross-validated evaluators (use canonical 5-fold split from data_split.json)
# ============================================================================
def eval_sklearn_model(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = N_FOLDS,
    n_repeats: int = 3,
) -> Dict[str, float]:
    """5-fold CV evaluator (manifest-driven).

    Manifest folds are fixed; repeats re-seed the model (``1000*rep + fold_id``).
    ``r2_std`` is a descriptive SD over fold x seed evaluations, not an SE.
    """
    records: List[Dict[str, float]] = []
    folds = list(kfold_folds(load_manifest()))
    for rep in range(n_repeats):
        for fold_id, tr, te in folds:
            sc = StandardScaler()
            X_tr = sc.fit_transform(X[tr])
            X_te = sc.transform(X[te])
            m = get_tree_model(model_name, seed=1000 * rep + int(fold_id))
            m.fit(X_tr, y[tr])
            p = np.clip(m.predict(X_te), 0, 1)
            records.append({
                "rep": rep, "fold": fold_id,
                "r2": r2_score(y[te], p),
                "mae": mean_absolute_error(y[te], p),
                "rmse": float(np.sqrt(mean_squared_error(y[te], p))),
                "pearson": float(pearsonr(y[te], p)[0]),
            })
    df = pd.DataFrame(records)
    return {
        "r2_mean": float(df["r2"].mean()),
        "r2_std": float(df["r2"].std()),
        "mae_mean": float(df["mae"].mean()),
        "rmse_mean": float(df["rmse"].mean()),
        "pearson_mean": float(df["pearson"].mean()),
    }


def eval_dual_branch(
    Xd: np.ndarray,
    Xo: np.ndarray,
    y: np.ndarray,
    n_folds: int = N_FOLDS,
    n_repeats: int = 2,
    hidden: int = 128,
) -> Dict[str, float]:
    """Dual-branch ANN 5-fold CV using data_split.json manifest.

    Early stopping / LR scheduling use a validation split taken from the
    TRAINING fold only; the test fold is never used for model selection and the
    reported R2 is the one at the best *validation* epoch (the previous
    implementation reported the max-over-epochs test R2).  Seeds vary by repeat.
    """
    from eval_protocol.models import DualBranchRegressor
    records: List[Dict[str, float]] = []
    folds = list(kfold_folds(load_manifest()))
    for rep in range(n_repeats):
        for fold_id, tr, te in folds:
            sd = StandardScaler(); so = StandardScaler()
            Xd_tr = sd.fit_transform(Xd[tr]); Xd_te = sd.transform(Xd[te])
            Xo_tr = so.fit_transform(Xo[tr]); Xo_te = so.transform(Xo[te])
            reg = DualBranchRegressor(
                n_first=Xd.shape[1], hidden=hidden, max_epochs=EPOCHS_DUAL_ANN,
                random_state=1000 * rep + fold_id, device=str(DEVICE))
            reg.fit(np.hstack([Xd_tr, Xo_tr]).astype(np.float32), y[tr])
            p_clip = np.clip(
                reg.predict(np.hstack([Xd_te, Xo_te]).astype(np.float32)), 0, 1)
            records.append({
                "rep": rep, "fold": fold_id,
                "r2": float(r2_score(y[te], p_clip)),
                "mae": float(mean_absolute_error(y[te], p_clip)),
                "rmse": float(np.sqrt(mean_squared_error(y[te], p_clip))),
                "pearson": float(pearsonr(y[te], p_clip)[0]),
            })
    df = pd.DataFrame(records)
    return {
        "r2_mean": float(df["r2"].mean()),
        "r2_std": float(df["r2"].std()),
        "mae_mean": float(df["mae"].mean()),
        "rmse_mean": float(df["rmse"].mean()),
        "pearson_mean": float(df["pearson"].mean()),
    }


# ============================================================================
# Stage 1: DRFP variant ablation
# ============================================================================
def stage1_drfp_ablation(force: bool = False) -> str:
    """Compare 4 DRFP variants via XGB on the holdout train pool (5-fold CV).

    Returns the winning variant key.  Writes:
        results_best_pipeline/drfp_ablation_meta.json
        results_best_pipeline/drfp_ablation_results.csv
    """
    log.info("=" * 72)
    log.info("  Stage 1: DRFP variant ablation")
    log.info("=" * 72)

    meta_path = ABLAT_OUT / "drfp_ablation_meta.json"
    csv_path = ABLAT_OUT / "drfp_ablation_results.csv"
    if not force and meta_path.exists():
        log.info("[stage1] %s already exists; loading (use --force to overwrite)", meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta["best_variant"]

    folds = list(kfold_folds(load_manifest()))
    _, X_xtb, X_cond, X_inter, y, df = load_data("full")
    Xo = np.hstack([X_xtb, X_cond, X_inter]).astype(np.float32)
    log.info(
        "  shared features: XTB(%d) + Cond(%d) + Inter(%d) = %dD  |  n=%d",
        X_xtb.shape[1], X_cond.shape[1], X_inter.shape[1], Xo.shape[1], len(y),
    )

    best_r2, best_variant = -np.inf, None
    rows: List[Dict[str, Any]] = []
    xd_cache: Dict[str, np.ndarray] = {}

    for vk, (col, label) in DRFP_VARIANTS.items():
        log.info("  [%s] %s ...", vk, label)
        Xd = parse_drfp_col(df[col]).astype(np.float32)
        xd_cache[vk] = Xd
        oof = np.zeros(len(y), dtype=np.float32)
        for fold_id, tr, te in folds:
            sd = StandardScaler(); so = StandardScaler()
            Xd_tr = sd.fit_transform(Xd[tr]); Xd_te = sd.transform(Xd[te])
            Xo_tr = so.fit_transform(Xo[tr]); Xo_te = so.transform(Xo[te])
            m = get_tree_model("XGB")
            m.fit(np.hstack([Xd_tr, Xo_tr]), y[tr])
            oof[te] = np.clip(m.predict(np.hstack([Xd_te, Xo_te])), 0, 1)
        r2 = r2_score(y, oof)
        mae = mean_absolute_error(y, oof)
        rmse = float(np.sqrt(mean_squared_error(y, oof)))
        pear = float(pearsonr(y, oof)[0])
        log.info("  [%s] R²=%.4f  RMSE=%.4f  MAE=%.4f  Pearson=%.4f", vk, r2, rmse, mae, pear)
        rows.append({
            "variant": vk, "variant_label": label, "drfp_col": col,
            "r2": r2, "rmse": rmse, "mae": mae, "pearson": pear,
        })
        if r2 > best_r2:
            best_r2, best_variant = r2, vk

    # ---- nested check of the selection (variant is chosen on the train pool only;
    #      the sweep score above is the max of K noisy scores -> optimistic) -------
    def _variant_fit_predict(vk, tr, te):
        Xd = xd_cache[vk]
        sd, so = StandardScaler().fit(Xd[tr]), StandardScaler().fit(Xo[tr])
        m = make_tree_model("XGB", seed=0)
        m.fit(np.hstack([sd.transform(Xd[tr]), so.transform(Xo[tr])]), y[tr])
        return np.clip(m.predict(np.hstack([sd.transform(Xd[te]), so.transform(Xo[te])])), 0, 1)

    log.info("  [stage1] nested selection check (inner 3-fold inside each outer fold)")
    nres = nested_select(list(DRFP_VARIANTS), folds, _variant_fit_predict, y,
                         inner_k=3, seed=0, log=log.debug)
    log.info("  [stage1] nested R²=%.4f | sweep (max) R²=%.4f | optimism=%+.4f | freq=%s",
             nres.outer_r2, best_r2, best_r2 - nres.outer_r2, nres.frequency)
    write_selection_meta(ABLAT_OUT / "drfp_selection_nested.json", nres,
                         stage="drfp_variant", model="XGB", sweep_best_r2=float(best_r2))

    ABLAT_OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "selection_note": ("best_variant is selected by CV on the 85% train pool only "
                           "(holdout untouched). best_r2 is the SELECTION score and is "
                           "optimistic; use nested_outer_r2 / holdout for reporting."),
        "nested_outer_r2": float(nres.outer_r2),
        "selection_optimism": float(best_r2 - nres.outer_r2),
        "selection_frequency": {str(k): int(v) for k, v in nres.frequency.items()},
        "best_variant": best_variant,
        "best_r2": float(best_r2),
        "best_drfp_col": DRFP_VARIANTS[best_variant][0],
        "best_label": DRFP_VARIANTS[best_variant][1],
        "all_variants": {
            v: {"r2": float(r["r2"]), "drfp_col": r["drfp_col"]}
            for v, r in zip(DRFP_VARIANTS, rows)
        },
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    log.info("  ✔ best DRFP variant: %s  R²=%.4f", best_variant, best_r2)
    log.info("  → %s", meta_path)
    return best_variant


# ============================================================================
# Stage 2: PCL-AE λ sweep (on best DRFP variant)
# ============================================================================
def stage2_lambda_sweep(
    best_variant: str,
    lambdas: Sequence[float] = LAMBDAS,
    ae_seeds: Sequence[int] = AE_SEEDS,
    force: bool = False,
    protocol: str = "honest",
    nested: bool = True,
) -> float:
    """λ sweep: train PCL-AE at each λ with multiple seeds, eval on 5-fold CV.

    The PCL-AE is fitted fold-internally (``protocol="honest"``: training rows only).
    The legacy sweep trained it on ALL rows and labels (= ``pretrain_frozen``), which
    makes the score rise with λ through label leakage; ``--protocol pretrain_frozen``
    reproduces that curve as a control.  λ is selected on the 85% train pool only
    (holdout untouched); with ``nested=True`` an additional nested-CV run reports the
    selection optimism of the sweep (RF on the PCL-AE embedding as inner scorer).
    The chosen λ, the protocol and the optimism are written to
    ``lambda_selection_meta.json``.

    Returns the best λ (max DualANN R²).
    Writes:
        results_lambda_ablation/lambda_results.csv
        results_lambda_ablation/lambda_results_raw.csv
        results_lambda_ablation/lambda_results.txt
    """
    log.info("=" * 72)
    log.info("  Stage 2: PCL-AE λ sweep  (best DRFP variant: %s)", best_variant)
    log.info("  λ range: %s  |  AE seeds: %s", list(lambdas), list(ae_seeds))
    log.info("=" * 72)

    csv_path = LAMB_OUT / "lambda_results.csv"
    if not force and csv_path.exists():
        log.info("[stage2] %s already exists; loading best λ (use --force to overwrite)", csv_path)
        df_existing = pd.read_csv(csv_path)
        best_lam = float(df_existing.loc[df_existing["ann_r2_mean"].idxmax(), "lambda"])
        log.info("  ✔ best λ (from existing CSV): %s", best_lam)
        return best_lam

    LAMB_OUT.mkdir(parents=True, exist_ok=True)

    X_drfp, X_xtb, X_cond, X_inter, y, _ = load_data(best_variant)
    X_other = np.hstack([X_xtb, X_cond, X_inter]).astype(np.float32)
    folds_cv = list(kfold_folds(load_manifest()))
    log.info("  protocol=%s  (PCL-AE is re-fitted on the TRAINING rows of every fold)", protocol)

    raw_records: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for lam in lambdas:
        log.info("  ─── λ = %s ───", lam)
        seed_ann_r2: List[float] = []
        seed_ann_pr: List[float] = []
        seed_rf_r2: List[float] = []
        seed_rf_pr: List[float] = []

        for ae_seed in ae_seeds:
            t1 = time.time()
            red = FoldReducer(X_drfp, y, folds_cv, method=f"pcl{LATENT_DIM}", scope=protocol,
                              enc_seed=ae_seed, lam=float(lam), device=str(DEVICE))
            rf = cv_tree("RF", red, None, y, n_repeats=1, seed0=ae_seed)
            ann = cv_dual(red, X_other, y, n_repeats=2, seed0=ae_seed, device=str(DEVICE),
                          max_epochs=EPOCHS_DUAL_ANN)
            ae_t = time.time() - t1

            seed_ann_r2.append(ann["r2_mean"])
            seed_ann_pr.append(ann["pearson_mean"])
            seed_rf_r2.append(rf["r2_mean"])
            seed_rf_pr.append(rf["pearson_mean"])

            log.info(
                "    seed=%d (%ds)  DualANN R²=%.4f  RF R²=%.4f",
                ae_seed, int(ae_t), ann["r2_mean"], rf["r2_mean"],
            )
            raw_records.append({
                "lambda": lam, "ae_seed": ae_seed, "protocol": protocol,
                "ann_r2": ann["r2_mean"], "ann_pearson": ann["pearson_mean"],
                "rf_r2": rf["r2_mean"], "rf_pearson": rf["pearson_mean"],
            })

        ann_r2_mean = float(np.mean(seed_ann_r2))
        ann_r2_std = float(np.std(seed_ann_r2))
        rf_r2_mean = float(np.mean(seed_rf_r2))
        rf_r2_std = float(np.std(seed_rf_r2))
        log.info(
            "  >>> λ=%5.2f  DualANN R²=%.4f±%.4f  RF R²=%.4f±%.4f",
            lam, ann_r2_mean, ann_r2_std, rf_r2_mean, rf_r2_std,
        )
        summary_rows.append({
            "lambda": lam,
            "ann_r2_mean": ann_r2_mean,
            "ann_r2_seed_std": ann_r2_std,
            "ann_pearson_mean": float(np.mean(seed_ann_pr)),
            "rf_r2_mean": rf_r2_mean,
            "rf_r2_seed_std": rf_r2_std,
            "rf_pearson_mean": float(np.mean(seed_rf_pr)),
        })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(csv_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(raw_records).to_csv(
        LAMB_OUT / "lambda_results_raw.csv", index=False, encoding="utf-8-sig",
    )

    best_row = df_sum.loc[df_sum["ann_r2_mean"].idxmax()]
    best_lam = float(best_row["lambda"])
    sel_meta: Dict[str, Any] = {
        "protocol": protocol, "best_lambda": best_lam,
        "best_lambda_sweep_ann_r2": float(best_row["ann_r2_mean"]),
        "lambdas": [float(l) for l in lambdas], "ae_seeds": [int(x) for x in ae_seeds],
        "selection_pool": "85% train pool (holdout untouched)",
        "criterion": "max mean DualANN R2 over AE seeds",
    }
    if nested and protocol != "pretrain_frozen":
        folds_n = list(kfold_folds(load_manifest()))

        def _lam_fit_predict(lam, tr, te):
            enc = PCLAEEncoder(latent_dim=LATENT_DIM, lambda_prop=float(lam),
                               epochs=EPOCHS_PCL_AE, random_state=int(ae_seeds[0]),
                               device=str(DEVICE), standardize_input=True)
            enc.fit(X_drfp[tr], y[tr])
            Ztr, Zte = enc.transform(X_drfp[tr]), enc.transform(X_drfp[te])
            sc = StandardScaler().fit(Ztr)
            m = make_tree_model("RF", seed=int(ae_seeds[0]))
            m.fit(sc.transform(Ztr), y[tr])
            return np.clip(m.predict(sc.transform(Zte)), 0, 1)

        log.info("  [stage2] nested λ selection (RF scorer, inner 3-fold)")
        nres = nested_select([float(l) for l in lambdas], folds_n, _lam_fit_predict, y,
                             inner_k=3, seed=0, log=log.debug)
        log.info("  [stage2] nested R²=%.4f | inner-best R²=%.4f | optimism=%+.4f | freq=%s",
                 nres.outer_r2, nres.inner_best_r2, nres.optimism, nres.frequency)
        sel_meta["nested"] = nres.to_meta()
    LAMB_OUT.mkdir(parents=True, exist_ok=True)
    (LAMB_OUT / "lambda_selection_meta.json").write_text(
        json.dumps(sel_meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log.info(
        "  ✔ best λ = %s  (DualANN R² = %.4f ± %.4f)",
        best_lam, best_row["ann_r2_mean"], best_row["ann_r2_seed_std"],
    )

    # Note: src/config.py auto-loads BEST_LAMBDA_PROP from this CSV on next import.
    # No in-script writeback to config.py is needed (and no longer supported).
    csv_cfg = PROJECT_ROOT / "results_lambda_ablation" / "lambda_results.csv"
    if csv_cfg.exists():
        log.info("  [config] src/config.py auto-loads BEST_LAMBDA_PROP from %s", csv_cfg)
    else:
        log.warning("  [config] lambda_results.csv missing; config.py will fall back")


    # Text report
    lines = [
        "=" * 72, "  PCL-AE λ Ablation Study — Report", "=" * 72,
        f"Latent dim: {LATENT_DIM}  |  Folds: {N_FOLDS}  |  AE seeds: {list(ae_seeds)}",
        "  λ         DualANN R²                  RF R²                   Best model",
        "  " + "-" * 78,
    ]
    for _, r in df_sum.iterrows():
        w = "DualANN" if r["ann_r2_mean"] > r["rf_r2_mean"] else "RF"
        lines.append(
            f"  {r['lambda']:5.2f}    {r['ann_r2_mean']:.4f}±{r['ann_r2_seed_std']:.4f}    "
            f"{r['rf_r2_mean']:.4f}±{r['rf_r2_seed_std']:.4f}    {w}"
        )
    lines.append("  " + "-" * 78)
    lines.append(
        f"\n  Optimal λ (DualANN): {best_lam}  "
        f"R²={best_row['ann_r2_mean']:.4f}±{best_row['ann_r2_seed_std']:.4f}"
    )
    text = "\n".join(lines)
    log.info("\n%s", text)
    (LAMB_OUT / "lambda_results.txt").write_text(text, encoding="utf-8")

    return best_lam


# ============================================================================
# Stage 3: full benchmark
# ============================================================================
def stage3_benchmark(
    best_variant: str,
    best_lambda: Optional[float] = None,
    force: bool = False,
    protocol: str = "honest",
) -> pd.DataFrame:
    """Full benchmark with the best DRFP variant + best λ.

    ``protocol``:
        honest / transductive_x / pretrain_frozen  -> DRFP reduction (scaler, PCA,
            AE, PCL-AE) is fitted fold-internally under that fit-scope
            (``eval_protocol.benchmark.FoldReducer``);
        presplit -> legacy path: whole-table reduction BEFORE the split (control
            used to quantify Delta_protocol).

    Writes results_best_pipeline/full_benchmark_results.csv (honest) or
    full_benchmark_results_<protocol>.csv (every other protocol).
    """
    log.info("=" * 72)
    log.info("  Stage 3: full benchmark  (variant=%s, λ=%s)", best_variant, best_lambda)
    log.info("=" * 72)

    out_csv = ABLAT_OUT / ("full_benchmark_results.csv" if protocol == "honest"
                           else f"full_benchmark_results_{protocol}.csv")
    if not force and out_csv.exists():
        log.info("[stage3] %s already exists; loading (use --force to overwrite)", out_csv)
        return pd.read_csv(out_csv)

    # The λ just selected by stage 2 wins; config's value is read at import time and can
    # be stale in the same process.  No numeric fallback: a made-up λ would silently
    # change every PCL-AE row of the benchmark.
    lambda_for_pcl = best_lambda if best_lambda is not None else _CFG_BEST_LAMBDA
    if lambda_for_pcl is None:
        raise RuntimeError("stage 3 needs a lambda: run stage 2 first "
                           "(results_lambda_ablation/lambda_results.csv).")
    lambda_for_pcl = float(lambda_for_pcl)
    log.info("  using λ = %s (stage 2 result, else config.py)", lambda_for_pcl)

    X_drfp, X_xtb, X_cond, X_inter, y, _ = load_data(best_variant)
    X_xtb_cond = np.hstack([X_xtb, X_cond]).astype(np.float32)
    X_xtb_cond_inter = np.hstack([X_xtb_cond, X_inter]).astype(np.float32)

    REDUCE_METHODS = [
        ("raw",    None, "DRFP-raw"),
        ("pca128", 128,  "PCA-128"),
        ("pca256", 256,  "PCA-256"),
        ("ae128",  128,  "AE-128"),
        ("ae256",  256,  "AE-256"),
        ("pcl128", 128,  f"PCL-AE-128(λ={lambda_for_pcl})"),
        ("pcl256", 256,  f"PCL-AE-256(λ={lambda_for_pcl})"),
    ]
    TREES = ["RF", "XGB", "LGBM"]

    all_results: List[Dict[str, Any]] = []
    best_r2, best_tag = -np.inf, ""

    # --- Part A: DRFP reduction × feature suffix × model --------------------
    log.info("  Part A: DRFP reduction × feature suffix × model  (protocol=%s)", protocol)
    folds_cv = list(kfold_folds(load_manifest()))
    dual_hp_201 = dict(max_epochs=EPOCHS_DUAL_ANN)
    for method, dim, label in REDUCE_METHODS:
        if protocol != "presplit":
            for row, tag in part_a_rows(
                    method, label, X_drfp, X_xtb, X_xtb_cond, X_xtb_cond_inter, y,
                    folds_cv, protocol, lam=float(lambda_for_pcl), device=str(DEVICE),
                    trees=TREES, log=log.info, dual_hp=dual_hp_201):
                all_results.append(row)
                if row["r2_mean"] > best_r2:
                    best_r2, best_tag = row["r2_mean"], tag
            continue
        if method == "raw":
            Xd_red = X_drfp
        else:
            scaler = StandardScaler()
            Xd_s = scaler.fit_transform(X_drfp).astype(np.float32)
            if method == "pca128":
                Xd_red = PCA(n_components=128, random_state=42).fit_transform(Xd_s).astype(np.float32)
            elif method == "pca256":
                Xd_red = PCA(n_components=256, random_state=42).fit_transform(Xd_s).astype(np.float32)
            elif method == "ae128":
                Xd_red = train_standard_ae(Xd_s, 128).astype(np.float32)
            elif method == "ae256":
                Xd_red = train_standard_ae(Xd_s, 256).astype(np.float32)
            elif method == "pcl128":
                Xd_red = train_pcl_ae(Xd_s, y, 128, lambda_for_pcl).astype(np.float32)
            elif method == "pcl256":
                Xd_red = train_pcl_ae(Xd_s, y, 256, lambda_for_pcl).astype(np.float32)
            else:  # pragma: no cover
                raise ValueError(f"unknown reduction method: {method!r}")

        suffix_map = {
            label:                  Xd_red,
            f"{label}_xtb":         np.hstack([Xd_red, X_xtb]).astype(np.float32),
            f"{label}_xtbc":        np.hstack([Xd_red, X_xtb_cond]).astype(np.float32),
            f"{label}_full":        np.hstack([Xd_red, X_xtb_cond_inter]).astype(np.float32),
        }

        for fsname, Xfull in suffix_map.items():
            log.info("    [%s] %s", fsname, Xfull.shape)
            for mname in TREES:
                t1 = time.time()
                m = eval_sklearn_model(mname, Xfull, y, n_folds=N_FOLDS, n_repeats=3)
                tag = f"{label} | {fsname} | {mname}"
                all_results.append({
                    "stage": "A_drfp_reduce", "drfp_method": label,
                    "feature_set": fsname, "model": mname,
                    **{k: m[k] for k in ["r2_mean", "r2_std", "mae_mean",
                                         "rmse_mean", "pearson_mean"]},
                    "feature_dim": Xfull.shape[1],
                    "time_s": time.time() - t1,
                })
                log.info(
                    "      %-5s R²=%.4f±%.4f  MAE=%.4f  (%ds)",
                    mname, m["r2_mean"], m["r2_std"], m["mae_mean"], int(time.time() - t1),
                )
                if m["r2_mean"] > best_r2:
                    best_r2, best_tag = m["r2_mean"], tag

            if Xfull.shape[1] >= 100 and method in ("raw", "pca128", "pca256", "pcl128", "pcl256"):
                n_drfp = Xd_red.shape[1]
                Xd_in = Xfull[:, :n_drfp]
                X_other = Xfull[:, n_drfp:]
                if X_other.shape[1] == 0:
                    continue
                t1 = time.time()
                m = eval_dual_branch(Xd_in, X_other, y, n_folds=N_FOLDS, n_repeats=2)
                tag = f"{label} | {fsname} | DualANN"
                all_results.append({
                    "stage": "A_drfp_reduce", "drfp_method": label,
                    "feature_set": fsname, "model": "DualANN",
                    **{k: m[k] for k in ["r2_mean", "r2_std", "mae_mean",
                                         "rmse_mean", "pearson_mean"]},
                    "feature_dim": Xfull.shape[1],
                    "time_s": time.time() - t1,
                })
                log.info(
                    "      DualANN R²=%.4f±%.4f  MAE=%.4f  (%ds)",
                    m["r2_mean"], m["r2_std"], m["mae_mean"], int(time.time() - t1),
                )
                if m["r2_mean"] > best_r2:
                    best_r2, best_tag = m["r2_mean"], tag

    # --- Part B: XTB / Cond / Inter baselines (no DRFP) ---------------------
    log.info("  Part B: XTB / Cond baselines (no DRFP)")
    baseline_sets = {
        "xtb": X_xtb,
        "cond": X_cond,
        "xtb_cond_inter": X_xtb_cond_inter,
    }
    for fsname, Xbase in baseline_sets.items():
        if Xbase.shape[1] == 0:
            continue
        for mname in TREES:
            t1 = time.time()
            m = eval_sklearn_model(mname, Xbase, y, n_folds=N_FOLDS, n_repeats=3)
            tag = f"{fsname} | {mname}"
            all_results.append({
                "stage": "B_no_drfp", "drfp_method": "NONE",
                "feature_set": fsname, "model": mname,
                **{k: m[k] for k in ["r2_mean", "r2_std", "mae_mean",
                                     "rmse_mean", "pearson_mean"]},
                "feature_dim": Xbase.shape[1],
                "time_s": time.time() - t1,
            })
            log.info(
                "      %-5s R²=%.4f±%.4f  (%ds)",
                mname, m["r2_mean"], m["r2_std"], int(time.time() - t1),
            )
            if m["r2_mean"] > best_r2:
                best_r2, best_tag = m["r2_mean"], tag

    # --- Part C: OOF ensemble (XGB+LGBM+DualANN on raw / pca128 / pca256) ---
    log.info("  Part C: OOF ensemble on raw / pca128 / pca256  (protocol=%s)", protocol)
    if protocol != "presplit":
        for feat_desc, _m in (("DRFP-raw", "raw"), ("PCA-128", "pca128"), ("PCA-256", "pca256")):
            red = FoldReducer(X_drfp, y, folds_cv, method=_m, scope=protocol,
                              lam=float(lambda_for_pcl), device=str(DEVICE))
            met = cv_ensemble(red, X_xtb_cond_inter, y, n_repeats=1, seed0=0,
                              device=str(DEVICE), max_epochs=EPOCHS_DUAL_ANN, patience=30)
            log.info("    [%s] ensemble R² (pooled) = %.4f", feat_desc, met["r2_mean"])
            all_results.append({
                "stage": "C_ensemble", "drfp_method": feat_desc,
                "feature_set": "ensemble", "model": "Ensemble",
                "r2_mean": met["r2_mean"], "r2_std": np.nan,
                "mae_mean": met["mae_mean"], "rmse_mean": met["rmse_mean"],
                "pearson_mean": met["pearson_mean"],
                "feature_dim": red.dim() + X_xtb_cond_inter.shape[1], "time_s": 0.0,
            })
            if met["r2_mean"] > best_r2:
                best_r2, best_tag = met["r2_mean"], f"Ensemble on {feat_desc}"
        reduction_pool = []
    scaler_p = StandardScaler()
    if protocol == "presplit":
        Xd_s = scaler_p.fit_transform(X_drfp).astype(np.float32)
        reduction_pool = [
            ("DRFP-raw", X_drfp.astype(np.float32)),
            ("PCA-128",  PCA(n_components=128, random_state=42).fit_transform(Xd_s).astype(np.float32)),
            ("PCA-256",  PCA(n_components=256, random_state=42).fit_transform(Xd_s).astype(np.float32)),
        ]
    folds_list = list(kfold_folds(load_manifest()))
    for feat_desc, Xd_red in reduction_pool:
        Xfull = np.hstack([Xd_red, X_xtb_cond_inter]).astype(np.float32)
        oof = np.zeros(len(y), dtype=np.float32)
        oof_cnt = np.zeros(len(y), dtype=np.float32)
        for fold_id, tr, te in folds_list:
            sd = StandardScaler(); so = StandardScaler()
            Xd_tr = sd.fit_transform(Xd_red[tr]); Xd_te = sd.transform(Xd_red[te])
            Xo_tr = so.fit_transform(X_xtb_cond_inter[tr]); Xo_te = so.transform(X_xtb_cond_inter[te])
            Xf_tr = np.hstack([Xd_tr, Xo_tr]); Xf_te = np.hstack([Xd_te, Xo_te])
            xg = get_tree_model("XGB", seed=1000 + int(fold_id)); xg.fit(Xf_tr, y[tr])
            lg = get_tree_model("LGBM", seed=1000 + int(fold_id)); lg.fit(Xf_tr, y[tr])
            # DualANN (early stopping on an inner split of the TRAIN fold only)
            bp = fit_predict_dual(Xd_tr, Xo_tr, y[tr], Xd_te, Xo_te,
                                  seed=1000 + fold_id, max_epochs=EPOCHS_DUAL_ANN,
                                  patience=30, device=str(DEVICE))
            oof[te] += (xg.predict(Xf_te) + lg.predict(Xf_te) + np.clip(bp, 0, 1)) / 3.0
            oof_cnt[te] += 1
        mask = oof_cnt > 0
        oof_avg = np.where(mask, oof / np.maximum(oof_cnt, 1), 0)
        pr2 = r2_score(y[mask], oof_avg[mask])
        log.info("    [%s] ensemble R² (pooled) = %.4f", feat_desc, pr2)
        all_results.append({
            "stage": "C_ensemble", "drfp_method": feat_desc,
            "feature_set": "ensemble", "model": "Ensemble",
            "r2_mean": float(pr2), "r2_std": np.nan,
            "mae_mean": float(mean_absolute_error(y[mask], oof_avg[mask])),
            "rmse_mean": float(np.sqrt(mean_squared_error(y[mask], oof_avg[mask]))),
            "pearson_mean": float(pearsonr(y[mask], oof_avg[mask])[0]),
            "feature_dim": Xfull.shape[1], "time_s": 0.0,
        })
        if pr2 > best_r2:
            best_r2, best_tag = pr2, f"Ensemble on {feat_desc}"

    # --- Save ---------------------------------------------------------------
    ABLAT_OUT.mkdir(parents=True, exist_ok=True)
    df_all = pd.DataFrame(all_results).sort_values("r2_mean", ascending=False)
    df_all.insert(0, "protocol", protocol)
    df_all["lambda_prop"] = float(lambda_for_pcl)
    df_all.to_csv(out_csv, index=False, encoding="utf-8-sig")
    log.info("=" * 72)
    log.info("  Top 20 results:")
    cols = ["stage", "drfp_method", "feature_set", "model",
            "r2_mean", "r2_std", "mae_mean", "pearson_mean"]
    log.info("\n%s", df_all.head(20)[cols].to_string(index=False))
    log.info("  ✔ best: %s  R²=%.4f", best_tag, best_r2)
    log.info("  → %s", out_csv)
    return df_all


# ============================================================================
# CLI / main
# ============================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DRFP variant ablation + PCL-AE λ sweep + full benchmark.",
    )
    p.add_argument(
        "--stage", type=int, choices=[1, 2, 3], default=None,
        help="Run only one stage (1=DRFP variants, 2=λ sweep, 3=full benchmark). "
             "Default: run all three in sequence.",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Overwrite existing outputs (meta.json / lambda_results.csv / "
             "full_benchmark_results.csv).",
    )
    p.add_argument(
        "--quick", action="store_true",
        help="Smoke-test mode: tiny λ grid (5 values) and 1 AE seed.",
    )
    p.add_argument(
        "--lambdas", type=str, default=None,
        help="Comma-separated λ list to override the default (e.g. '0,1,10,50,200').",
    )
    p.add_argument(
        "--protocol", default="honest",
        choices=["honest", "transductive_x", "pretrain_frozen", "presplit"],
        help="Stage-3 evaluation protocol. honest (default): DRFP reduction fitted "
             "on the training rows of each fold only. presplit: legacy whole-table "
             "reduction before the split (control for Delta_protocol).",
    )
    p.add_argument(
        "--no-nested", action="store_true",
        help="Skip the nested-CV selection-optimism check in stages 1-2 (faster).",
    )
    p.add_argument(
        "--verbose", action="store_true", help="Enable DEBUG-level logging.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    ABLAT_OUT.mkdir(parents=True, exist_ok=True)
    LAMB_OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    log.info("=" * 72)
    log.info("  201_ablation.py  |  device: %s  |  CUDA: %s",
             DEVICE, torch.cuda.is_available())
    log.info("=" * 72)

    stages = [args.stage] if args.stage else [1, 2, 3]
    best_variant: Optional[str] = None
    best_lambda: Optional[float] = None

    if 1 in stages:
        best_variant = stage1_drfp_ablation(force=args.force)

    if 2 in stages:
        if best_variant is None:
            # Need best variant for stage 2 — try to load from existing meta.
            meta_path = ABLAT_OUT / "drfp_ablation_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                best_variant = meta["best_variant"]
                log.info("[stage2] using best variant from existing meta: %s", best_variant)
            else:
                log.error("[stage2] no best variant available; run stage 1 first")
                return 1

        lambdas: Sequence[float] = LAMBDAS
        seeds: Sequence[int] = AE_SEEDS
        if args.quick:
            lambdas = (0.0, 1.0, 10.0, 100.0, 200.0)
            seeds = (42,)
            log.info("[--quick] using tiny λ grid: %s", list(lambdas))
        elif args.lambdas:
            lambdas = tuple(float(s) for s in args.lambdas.split(","))
            log.info("[--lambdas] using custom grid: %s", list(lambdas))

        best_lambda = stage2_lambda_sweep(
            best_variant, lambdas=lambdas, ae_seeds=seeds, force=args.force,
            protocol=args.protocol if args.protocol != "presplit" else "pretrain_frozen",
            nested=not args.no_nested,
        )

    if 3 in stages:
        if best_variant is None:
            meta_path = ABLAT_OUT / "drfp_ablation_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                best_variant = meta["best_variant"]
            else:
                log.error("[stage3] no best variant available; run stage 1 first")
                return 1
        stage3_benchmark(
            best_variant, best_lambda=best_lambda, force=args.force,
            protocol=args.protocol,
        )

    total = time.time() - t0
    log.info("=" * 72)
    log.info("  ALL DONE — total: %.0fs (%.1f min)", total, total / 60)
    log.info("  Stage 1 meta: %s", ABLAT_OUT / "drfp_ablation_meta.json")
    log.info("  Stage 2:      %s", LAMB_OUT / "lambda_results.csv")
    log.info("  Stage 3:      %s", ABLAT_OUT / "full_benchmark_results.csv")
    log.info("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())