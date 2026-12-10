# -*- coding: utf-8 -*-
"""
generate_shap_for_901.py
========================

Out-of-sample (leave-one-substrate-out) per-row SHAP for the 901 matrix
rebuild (``901_rebuild_matrix.py``).

Units
-----
``y`` is modelled as a **fraction (0-1)**, so SHAP values are in fraction units.
This differs from the 701-series per-substrate SHAP tables (percent units).  The two
files are therefore NOT interchangeable and this script never touches the
701 artefact ``results_step4_5_v2/per_substrate_shap_v2/shap_xtb_values.csv``.

Protocol
--------
GroupKFold by ``reactant_name`` with one fold per substrate (leave-one-
substrate-out).  Every row is explained by a model that never saw its
substrate.  XGBoost is trained with a FIXED number of trees: the held-out
substrate is never used for early stopping, so ``predicted_yield`` and
``residual`` are not optimistically biased.  SHAP values come from XGBoost's
native ``pred_contribs`` (no ``shap`` dependency).

Feature schema (32, identical order to the 701 series)
-----------------------------------------------------
7 xTB raw + 6 derived + 4 catalyst + cat_electrophilicity + 3 solvent
+ 6 condition + 5 mechanism one-hot.  Temperature / pressure / time are
resolved through ``utils_features.require_cond_cols`` so a renamed column
raises instead of silently shrinking the block.

Output
------
results_step4_5_v2/per_substrate_shap_v2/shap_xtb_values_oos_fraction.csv
  row_index, reactant_name, catalyst_system_type, actual_yield (%),
  predicted_yield (%), residual (%), + 32 SHAP columns (fraction units)

Usage
-----
    python src/analysis/diagnostics/generate_shap_for_901.py
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.environ.get("CO2_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from utils_features import require_cond_cols  # noqa: E402

DATA_EXTENDED = os.path.join(PROJECT_ROOT, "results", "results_cho_diagnostic",
                             "co2_drfp_xtb_extended.csv")
MECH_CSV = os.path.join(PROJECT_ROOT, "data", "processed", "catalyst_mechanism.csv")
OUT_CSV = os.path.join(PROJECT_ROOT, "results_step4_5_v2", "per_substrate_shap_v2",
                       "shap_xtb_values_oos_fraction.csv")

RANDOM_STATE = 42
MECH_CLASSES = ["NUC", "LAC", "BAS", "BIF", "OTH"]
XGB_KW = dict(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=2.0,
    random_state=RANDOM_STATE, verbosity=0, n_jobs=-1,
)


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Load the master table with the same filters as the 701 series."""
    df = pd.read_csv(DATA_EXTENDED, encoding="utf-8-sig")
    df = df[df["extraction_status"] == "valid"].copy()
    df = df.dropna(subset=["yield (%)"])
    df = df[df["yield (%)"] > 0].reset_index(drop=True)
    n0 = len(df)

    # Mechanism label per catalyst_1_name (same merge as 701_xtb_shap_infra).
    # De-duplicate the lookup so the merge can never change the row count.
    mech = pd.read_csv(MECH_CSV)[["name", "mechanism"]].rename(
        columns={"name": "catalyst_1_name", "mechanism": "mech_label"})
    mech = mech.drop_duplicates("catalyst_1_name", keep="first")
    df = df.merge(mech, on="catalyst_1_name", how="left")
    df["mech_label"] = df["mech_label"].fillna("UNK")
    assert len(df) == n0, "mechanism merge changed the row count"
    return df


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)


def _fill_median(arr: np.ndarray) -> np.ndarray:
    med = np.nanmedian(arr) if np.isfinite(arr).any() else 0.0
    return np.where(np.isfinite(arr), arr, med)


# ---------------------------------------------------------------------------
# 2. Features (32-D, order identical to the 701 series)
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    xtb_raw = ["sub_homo_eV", "sub_lumo_eV", "sub_gap_eV", "sub_dipole_D",
               "co2_homo_eV", "co2_lumo_eV", "co2_gap_eV",
               "cat_homo_eV", "cat_lumo_eV", "cat_gap_eV", "cat_dipole_D",
               "solv_homo_eV", "solv_lumo_eV", "solv_gap_eV"]
    missing = [c for c in xtb_raw if c not in df.columns]
    if missing:
        raise KeyError(f"master table lacks xTB columns: {missing}")

    def v(c):
        return np.nan_to_num(_num(df, c), nan=0.0)

    sub_gap, cat_homo = v("sub_gap_eV"), v("cat_homo_eV")
    sub_lumo, cat_lumo = v("sub_lumo_eV"), v("cat_lumo_eV")

    hardness = sub_gap / 2.0
    softness = np.where(hardness > 0, 1.0 / (2.0 * np.where(hardness > 0, hardness, 1.0)), 0.0)
    cat_elec = (cat_homo + cat_lumo) ** 2 / (2.0 * np.where(sub_gap > 0, sub_gap, 1.0))
    derived = np.column_stack([
        cat_homo - sub_lumo,      # delta_E_HL
        cat_lumo - sub_lumo,      # delta_E_LL
        hardness,                 # global_hardness
        softness,                 # global_softness
        -cat_homo,                # nucleophilicity
        cat_lumo,                 # electrophilicity
        cat_elec,                 # cat_electrophilicity
    ])
    names = xtb_raw + ["delta_E_HL", "delta_E_LL", "global_hardness", "global_softness",
                       "nucleophilicity", "electrophilicity", "cat_electrophilicity"]
    X_xtb = np.column_stack([np.column_stack([v(c) for c in xtb_raw]), derived])

    # Conditions: T, P, t resolved by real column name (raises if any is missing).
    t_col, p_col, h_col = require_cond_cols(df)
    temp = _fill_median(_num(df, t_col))
    press = _fill_median(_num(df, p_col))
    time_log = np.log1p(np.maximum(_fill_median(_num(df, h_col)), 0.0))

    loadings = np.zeros(len(df))
    for i in range(1, 5):
        lc = f"catalyst_{i}_loading_mol%"
        if lc in df.columns:
            loadings += np.nan_to_num(_num(df, lc), nan=0.0)
    loading_log = np.log1p(np.maximum(loadings, 0.0))

    has_solvent = (df["all_solvents_normalized"].notna() &
                   (df["all_solvents_normalized"].astype(str).str.strip() != "")
                   ).astype(float).to_numpy()
    has_reagent = (
        (df["reagent_1_name"].notna() & (df["reagent_1_name"].astype(str).str.strip() != "")) |
        (df["reagent_2_name"].notna() & (df["reagent_2_name"].astype(str).str.strip() != ""))
    ).astype(float).to_numpy()
    X_cond = np.column_stack([temp, press, time_log, loading_log, has_solvent, has_reagent])
    cond_names = ["temperature", "pressure", "time_log", "loading_log",
                  "has_solvent", "has_reagent"]

    X_mech = np.column_stack([(df["mech_label"].to_numpy() == m).astype(float)
                              for m in MECH_CLASSES])
    mech_names = [f"mech_{m}" for m in MECH_CLASSES]

    X = np.hstack([X_xtb, X_cond, X_mech]).astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    names = names + cond_names + mech_names
    assert X.shape[1] == len(names) == 32, f"expected 32 features, got {X.shape[1]}"
    return X, names


# ---------------------------------------------------------------------------
# 3. Leave-one-substrate-out SHAP
# ---------------------------------------------------------------------------
def compute_shap_per_row(df: pd.DataFrame, X: np.ndarray, feat_names: list[str],
                         y: np.ndarray) -> pd.DataFrame:
    """One fold per substrate; accumulate per-row SHAP and predictions."""
    groups = df["reactant_name"].to_numpy()
    n_folds = len(np.unique(groups))
    gkf = GroupKFold(n_splits=n_folds)

    n_rows, n_feat = X.shape
    shap_all = np.zeros((n_rows, n_feat))
    pred_all = np.zeros(n_rows)
    covered = np.zeros(n_rows, dtype=np.int32)

    for k, (tr, va) in enumerate(gkf.split(X, y, groups), start=1):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])

        model = xgb.XGBRegressor(**XGB_KW)
        model.fit(X_tr, y[tr])          # fixed n_estimators: no held-out early stopping

        dva = xgb.DMatrix(X_va, feature_names=feat_names)
        contribs = model.get_booster().predict(dva, pred_contribs=True,
                                               validate_features=False)
        shap_all[va] = contribs[:, :-1]  # last column is the bias term
        pred_all[va] = model.predict(X_va)
        covered[va] += 1

        r2 = r2_score(y[va], pred_all[va]) if len(va) > 1 else float("nan")
        print(f"  fold {k}/{n_folds}: held-out={groups[va[0]]}, n={len(va)}, R2={r2:.4f}")

    assert (covered == 1).all(), "some rows were not covered exactly once"

    out = pd.DataFrame(shap_all, columns=feat_names)
    out.insert(0, "row_index", np.arange(n_rows))
    out.insert(1, "reactant_name", groups)
    out.insert(2, "catalyst_system_type", df["catalyst_system_type"].to_numpy())
    out.insert(3, "actual_yield", y * 100.0)
    out.insert(4, "predicted_yield", pred_all * 100.0)
    out.insert(5, "residual", (y - pred_all) * 100.0)
    return out


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("generate_shap_for_901.py  (leave-one-substrate-out SHAP, fraction units)")
    print("=" * 60)

    df = load_data()
    print(f"[1/3] {len(df)} valid rows, {df['reactant_name'].nunique()} substrates")

    X, feat_names = build_features(df)
    y = df["yield (%)"].to_numpy(dtype=np.float64) / 100.0
    print(f"[2/3] X shape {X.shape}")

    print("[3/3] SHAP per held-out substrate")
    shap_df = compute_shap_per_row(df, X, feat_names, y)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    shap_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nWritten: {OUT_CSV} ({os.path.getsize(OUT_CSV):,} bytes)")

    r2 = r2_score(shap_df["actual_yield"], shap_df["predicted_yield"])
    mae = float(np.abs(shap_df["residual"]).mean())
    print(f"Pooled LOSO R2 = {r2:.4f}, MAE = {mae:.2f} pp, N = {len(shap_df)}")


if __name__ == "__main__":
    main()
