# -*- coding: utf-8 -*-
"""
701_xtb_shap_infra.py
=====================
Shared infrastructure for the **701-series** SHAP control experiments.

Why this exists (and why we DON'T reuse ``_shap_infra.py`` from
``src/models/benchmarks/``):
    The 807/808/809 scripts use ``latent(128) + XTB(43) + Cond(7) = 180-D`` features.
    In that joint feature space, sub_homo_eV's marginal SHAP contribution is
    absorbed by the latent block (effect size ~1e-5), making the SHAP
    chemically uninterpretable.

    The 701-series uses **XTB-only descriptors** (~32-D), which keeps
    sub_homo_eV at the original magnitude (~10^1) and is chemically
    interpretable.  See docs/supplementary/S3_1_per_substrate_shap.md for
    the canonical baseline.

Public API
----------
* ``load_xtb_data()`` -read master CSV, return (df, X, names, y) on the
* ``load_xtb_data()`` -read master CSV, return (df, X, names, y); the feature
  pipeline is **identical** to ``build_xtb_cond_features()`` below.
  return the canonical (model, shap_values, X_te, scaler, names) tuple.
* ``train_rf_shap()`` -same but RandomForest + TreeExplainer.
* ``bootstrap_shap_ci_xgb()`` -bootstrap CI for SHAP mean on a held-out group.
* ``permutation_test_xgb()`` -LOCO-style permutation test for a feature's
  reversal (shuffles the **group label**, not y, to preserve signal).

All functions are stateless; RNG via ``random_state``.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

# ── Paths ──
PROJECT_ROOT = Path(
    os.environ.get("CO2_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_CSV = PROJECT_ROOT / "results" / "results_cho_diagnostic" / "co2_drfp_xtb_extended.csv"
MECH_CSV = PROJECT_ROOT / "data" / "processed" / "catalyst_mechanism.csv"

# Output root for the new 701-series
OUT_BASE = PROJECT_ROOT / "results_step4_5_v2"

SUBSTRATE_ORDER = [
    "Cyclohexene oxide",         # CHO -intra-ring epoxide (key reversal substrate)
    "Propylene oxide",           # PO  -terminal
    "Styrene oxide",             # SO  -terminal
    "Epichlorohydrin",           # ECH -terminal
    "Isopropyl glycidyl ether",  # IGE -terminal
]
CHO_NAME = "Cyclohexene oxide"
TERMINAL_NAMES = [s for s in SUBSTRATE_ORDER if s != CHO_NAME]

CATALYST_TYPES = ["ionic_liquid", "metal_halide", "organic_base", "mixed_system"]

# ── Logger ──
logger = logging.getLogger("xtb_shap_infra")
if not logger.handlers:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(h)
    logger.setLevel(logging.INFO)


# ============================================================================
# 1. Feature engineering
# ============================================================================
def _sanitize(s: str) -> str:
    """Replace Unicode chars in column names that crash xgboost pred_contribs."""
    return (s.replace("\u00b0", "deg")
             .replace("\u0394", "Delta")
             .replace("\u00d7", "x")
             .replace("\u2014", "-")
             .replace("\u2013", "-")
             .replace(" ", "_"))


def build_xtb_cond_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    Build the canonical XTB + condition feature matrix.

    Returns (X, names) where names is the *original* (unsanitized) list -    callers pass ``_sanitize(name)`` when feeding XGBoost to avoid
    pred_contribs column-name issues on Windows.

    Reimplements the earlier per-substrate feature engineering line-for-line.
    """
    XTB_RAW = [
        "sub_homo_eV", "sub_lumo_eV", "sub_gap_eV", "sub_dipole_D",
        "co2_homo_eV", "co2_lumo_eV", "co2_gap_eV",
        "cat_homo_eV", "cat_lumo_eV", "cat_gap_eV", "cat_dipole_D",
        "solv_homo_eV", "solv_lumo_eV", "solv_gap_eV",
    ]
    XTB_avail = [c for c in XTB_RAW if c in df.columns]

    def _safe_col(col: str, default=0.0) -> np.ndarray:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(dtype=np.float64)
        return np.full(len(df), default, dtype=np.float64)

    # XTB raw values
    XTB_raw_vals = np.column_stack([_safe_col(c) for c in XTB_avail])

    # Derived indices (chemistry)
    sub_homo = _safe_col("sub_homo_eV")
    sub_lumo = _safe_col("sub_lumo_eV")
    cat_homo = _safe_col("cat_homo_eV")
    cat_lumo = _safe_col("cat_lumo_eV")
    co2_lumo = _safe_col("co2_lumo_eV")
    delta_E_HL   = cat_homo - sub_lumo          # catalyst HOMO - substrate LUMO
    delta_E_LL   = cat_lumo - co2_lumo          # catalyst LUMO - CO2 LUMO
    global_hardness = 0.5 * (cat_homo - cat_lumo)  # Pearson-style proxy
    global_softness = 1.0 / (global_hardness + 1e-6)
    nucleophilicity = -cat_homo                  # higher → better donor
    electrophilicity = cat_lumo                  # lower → better acceptor
    cat_electrophilicity = cat_lumo - sub_homo   # relative to substrate donor

    X_xtb = np.column_stack([
        XTB_raw_vals, delta_E_HL, delta_E_LL, hardness := global_hardness,
        softness := global_softness,
        nucleophilicity, electrophilicity, cat_electrophilicity,
    ])
    XTB_NAMES = XTB_avail + [
        "delta_E_HL", "delta_E_LL", "global_hardness", "global_softness",
        "nucleophilicity", "electrophilicity", "cat_electrophilicity",
    ]

    # Conditions
    temp_col = ([c for c in df.columns if "temperature" in c.lower()] or [None])[0]
    if temp_col:
        temp_arr = pd.to_numeric(df[temp_col], errors="coerce").fillna(
            pd.to_numeric(df[temp_col], errors="coerce").median()
        ).to_numpy(dtype=np.float64)
    else:
        temp_arr = np.zeros(len(df), dtype=np.float64)

    press_arr = pd.to_numeric(df["pressure (MPa)"], errors="coerce").fillna(
        pd.to_numeric(df["pressure (MPa)"], errors="coerce").median()
    ).to_numpy(dtype=np.float64)
    time_arr = pd.to_numeric(df["time (h)"], errors="coerce").fillna(
        pd.to_numeric(df["time (h)"], errors="coerce").median()
    ).to_numpy(dtype=np.float64)
    time_log = np.log1p(np.maximum(time_arr, 0.0))

    loadings = np.zeros(len(df), dtype=np.float64)
    for lc in [f"catalyst_{i}_loading_mol%" for i in range(1, 5)]:
        if lc in df.columns:
            vals = pd.to_numeric(df[lc], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            loadings += np.nan_to_num(vals, nan=0.0)
    loading_log = np.log1p(np.maximum(loadings, 0.0))

    has_solvent = (
        df["all_solvents_normalized"].notna() &
        (df["all_solvents_normalized"].astype(str).str.strip() != "")
    ).astype(float).to_numpy()
    has_reagent = (
        (df["reagent_1_name"].notna() & (df["reagent_1_name"].astype(str).str.strip() != "")) |
        (df["reagent_2_name"].notna() & (df["reagent_2_name"].astype(str).str.strip() != ""))
    ).astype(float).to_numpy()

    X_cond = np.column_stack([temp_arr, press_arr, time_log, loading_log, has_solvent, has_reagent])
    COND_NAMES = ["temperature", "pressure", "time_log", "loading_log", "has_solvent", "has_reagent"]

    X = np.hstack([X_xtb, X_cond]).astype(np.float64)
    names = XTB_NAMES + COND_NAMES
    return X, names


def add_mech_one_hot(X: np.ndarray, names: list[str],
                     df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Append one-hot columns for the 5 mechanism classes."""
    mech_classes = ["NUC", "LAC", "BAS", "BIF", "OTH"]
    one_hot = np.zeros((len(df), len(mech_classes)), dtype=np.float64)
    for i, mc in enumerate(mech_classes):
        one_hot[:, i] = (df["mech_label"].values == mc).astype(np.float64)
    new_names = names + [f"mech_{m}" for m in mech_classes]
    return np.hstack([X, one_hot]), new_names


# ============================================================================
# 2. Data loading
# ============================================================================
def load_xtb_data(include_mech: bool = True) -> tuple[pd.DataFrame, np.ndarray, list[str], np.ndarray]:
    """
    Load and clean the master CSV, build the XTB + condition feature matrix
    (plus optional mech one-hot), return the 4-tuple (df, X, names, y).

    Returns
    -------
    df     : canonical-cleaned DataFrame (after ``load_data`` rules)
    X      : (n, ~32) float64  (or ~37 with mech one-hot)
    names  : list[str] of feature names (unsanitized)
    y      : (n,) yield (%) in 0-100 scale
    """
    if not DATA_CSV.exists():
        raise FileNotFoundError(
            f"Data CSV not found: {DATA_CSV}\n"
            "Please run the full pipeline (Tier 1) first."
        )

    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
    df = df[df["extraction_status"] == "valid"].copy()
    df = df.dropna(subset=["yield (%)"])
    df = df[df["yield (%)"] > 0].reset_index(drop=True)

    # Catalyst type aggregation
    df["catalyst_system_type_agg"] = np.where(
        df["catalyst_system_type"].isin(["ionic_liquid", "metal_halide", "mixed_system"]),
        df["catalyst_system_type"],
        "other",
    )

    # Mechanism merge
    mech = pd.read_csv(MECH_CSV)
    mech = mech[["name", "mechanism"]].rename(
        columns={"name": "catalyst_1_name", "mechanism": "mech_label"})
    df = df.merge(mech, on="catalyst_1_name", how="left")
    df["mech_label"] = df["mech_label"].fillna("UNK")

    # Features
    X_base, names = build_xtb_cond_features(df)
    if include_mech:
        X, names = add_mech_one_hot(X_base, names, df)
    else:
        X = X_base
    y = df["yield (%)"].to_numpy(dtype=np.float64)

    # Sanitize any NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    logger.info(
        "load_xtb_data: n=%d, X.shape=%s, n_features=%d, "
        "n_substrates=%d, yield range [%.1f, %.1f]",
        len(df), X.shape, len(names),
        df["reactant_name"].nunique(), float(y.min()), float(y.max()),
    )
    return df, X, names, y


# ============================================================================
# 3. XGBoost training + SHAP (pred_contribs, no shap-library dep)
# ============================================================================
def train_xgb_shap(X_tr, y_tr, X_te, feature_names,
                   n_estimators: int = 400,
                   max_depth: int = 6,
                   learning_rate: float = 0.05,
                   random_state: int = 42,
                   return_pred: bool = False):
    """
    Train XGBoost and return (model, shap_values, X_te_scaled, scaler, names_safe, [pred]).

    SHAP values are computed via the built-in pred_contribs=True path
    (no ``shap`` library required).  Returns an (n_test, n_feat) array
    in **percent yield units**, as in the per-substrate SHAP tables.

    Parameters
    ----------
    X_tr, y_tr : training set
    X_te       : test set (must be a 2D matrix)
    feature_names : list of unsanitized column names
    return_pred : if True, also return (pred_te, r2)
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    import xgboost as xgb

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr).astype(np.float64)
    X_te_s = sc.transform(X_te).astype(np.float64)
    safe_names = [_sanitize(n) for n in feature_names]

    model = xgb.XGBRegressor(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=random_state, n_jobs=-1, verbosity=0,
    )
    model.fit(X_tr_s, y_tr)
    dtest = xgb.DMatrix(X_te_s, feature_names=safe_names)
    contribs = model.get_booster().predict(dtest, pred_contribs=True)
    sv = contribs[:, :-1]  # last col is expected_value
    pred = model.predict(X_te_s)

    if not return_pred:
        return model, sv, X_te_s, sc, safe_names

    # Caller must have supplied X_te and y_te; we evaluate on test set
    # NB: this function does NOT take y_te; r2 is set to NaN by convention
    # and the caller (``loco_xgb``) computes the real r2 itself.
    r2 = float("nan")
    return model, sv, X_te_s, sc, safe_names, pred, r2


# ============================================================================
# 4. Random Forest + SHAP (TreeExplainer)
# ============================================================================
def train_rf_shap(X_tr, y_tr, X_te, feature_names,
                  n_estimators: int = 500,
                  max_depth: int = 8,
                  min_samples_leaf: int = 3,
                  random_state: int = 42,
                  return_pred: bool = False):
    """Train RF and return SHAP values via ``shap.TreeExplainer``."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    from sklearn.ensemble import RandomForestRegressor
    import shap

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr).astype(np.float64)
    X_te_s = sc.transform(X_te).astype(np.float64)
    safe_names = [_sanitize(n) for n in feature_names]

    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=-1,
    )
    model.fit(X_tr_s, y_tr)
    pred = model.predict(X_te_s)
    explainer = shap.TreeExplainer(model)
    sv = np.asarray(explainer.shap_values(X_te_s), dtype=np.float64)
    if sv.ndim == 3:
        sv = sv[..., 0]

    if not return_pred:
        return model, sv, X_te_s, sc, safe_names

    r2 = float(r2_score(y_tr, model.predict(X_tr_s)))
    return model, sv, X_te_s, sc, safe_names, pred, r2


# ============================================================================
# 5. LOCO driver (generic)
# ============================================================================
def loco_loso_split(df: pd.DataFrame, group_col: str, group_val):
    """Return boolean masks for (group == group_val) and its complement."""
    mask = (df[group_col].values == group_val)
    return mask, ~mask


def loco_xgb(df, X, names, y, group_val, group_col: str = "reactant_name",
             random_state: int = 42, **xgb_kwargs):
    """One-shot LOCO for XGBoost. Returns dict with shap_mean, shap_std, n_test, r2."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    import xgboost as xgb

    test_mask, train_mask = loco_loso_split(df, group_col, group_val)
    if test_mask.sum() < 5 or train_mask.sum() < 20:
        logger.warning("  Skipping (n_test=%d, n_train=%d)", test_mask.sum(), train_mask.sum())
        return None

    X_tr, y_tr = X[train_mask], y[train_mask]
    X_te, y_te = X[test_mask], y[test_mask]

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr).astype(np.float64)
    X_te_s = sc.transform(X_te).astype(np.float64)
    safe_names = [_sanitize(n) for n in names]

    model = xgb.XGBRegressor(
        n_estimators=xgb_kwargs.get("n_estimators", 400),
        max_depth=xgb_kwargs.get("max_depth", 6),
        learning_rate=xgb_kwargs.get("learning_rate", 0.05),
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=random_state, n_jobs=-1, verbosity=0,
    )
    model.fit(X_tr_s, y_tr)
    dtest = xgb.DMatrix(X_te_s, feature_names=safe_names)
    contribs = model.get_booster().predict(dtest, pred_contribs=True)
    sv = contribs[:, :-1]
    pred = model.predict(X_te_s)
    r2 = float(r2_score(y_te, pred))

    return dict(
        shap_mean=sv.mean(axis=0),
        shap_std=sv.std(axis=0),
        n_test=int(test_mask.sum()),
        r2=r2,
        shap_values=sv,
        pred=pred,
    )


# ============================================================================
# 6. Bootstrap CI for SHAP mean (test-set resampling, training fixed)
# ============================================================================
def bootstrap_shap_ci_xgb(
    X: np.ndarray, y: np.ndarray, group_mask: np.ndarray,
    feature_names: list[str],
    n_bootstrap: int = 100,
    random_state: int = 42,
    n_estimators: int = 300,
) -> pd.DataFrame:
    """
    95% bootstrap CI for the **test-set** mean SHAP value per feature.

    Each iteration:
        1. Train XGBoost once on (X[~mask], y[~mask]).
        2. Resample the test group with replacement.
        3. Evaluate SHAP mean on the bootstrap resampled test rows.
        4. Record the per-feature mean SHAP.

    Training is held fixed (one refit per call), so total runtime is
    O(1 refit + n_bootstrap predictions).

    Scope of the CI: only the held-out rows are resampled.  The fitted model is
    NOT retrained, so the interval excludes model/seed/training-set variance and
    is narrower than a retrain-bootstrap CI (cf. 807_cross_model_shap.py, which
    resamples training rows and refits).  Rows within one substrate share the
    same substrate-level descriptors, so they are not independent draws; read the
    CI as sampling spread of the held-out mean for this one fitted model, not as
    a population-level significance test.
    """
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    rng = np.random.default_rng(random_state)
    safe_names = [_sanitize(n) for n in feature_names]

    # Train once
    X_tr, y_tr = X[~group_mask], y[~group_mask]
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr).astype(np.float64)
    model = xgb.XGBRegressor(
        n_estimators=n_estimators, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=random_state, n_jobs=-1, verbosity=0,
    )
    model.fit(X_tr_s, y_tr)
    dtrain = xgb.DMatrix(X_tr_s, feature_names=safe_names)

    # Bootstrap the test group
    n_test = int(group_mask.sum())
    idx_test = np.where(group_mask)[0]
    shap_boot = []
    for b in range(n_bootstrap):
        boot_idx = rng.choice(idx_test, size=n_test, replace=True)
        X_b = sc.transform(X[boot_idx]).astype(np.float64)
        db = xgb.DMatrix(X_b, feature_names=safe_names)
        contribs = model.get_booster().predict(db, pred_contribs=True)
        sv_b = contribs[:, :-1].astype(np.float64)
        shap_boot.append(sv_b.mean(axis=0))
    shap_boot = np.asarray(shap_boot)  # (n_bootstrap, n_feat)

    ci_lo = np.percentile(shap_boot, 2.5, axis=0)
    ci_hi = np.percentile(shap_boot, 97.5, axis=0)
    shap_mean = shap_boot.mean(axis=0)
    p_zero = ((shap_boot < 0) != (shap_mean < 0)).mean(axis=0)

    return pd.DataFrame({
        "feat_name": feature_names,
        "shap_mean": shap_mean,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_zero": p_zero,
    })


# ============================================================================
# 7. Permutation test for SHAP reversal (LOCO-style null)
# ============================================================================
def permutation_test_xgb(
    X: np.ndarray, y: np.ndarray, group_mask: np.ndarray,
    feature_names: list[str],
    feature_of_interest: str,
    n_perm: int = 1000,
    random_state: int = 42,
    n_estimators: int = 300,
    groups: Optional[np.ndarray] = None,
) -> dict:
    """
    Permutation test: under the null, the SHAP mean of ``feature_of_interest``
    is the same when we randomly permute **group membership** (not y).

    Returns
    -------
    dict with keys: observed, perm_means, p_value, significant, feature, n_perm
    """
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    if groups is None:
        raise ValueError("groups must be provided for permutation_test_xgb")
    groups = np.asarray(groups)
    rng = np.random.default_rng(random_state)
    feat_idx = feature_names.index(feature_of_interest)

    # Observed
    X_tr, y_tr = X[~group_mask], y[~group_mask]
    X_te, y_te = X[group_mask], y[group_mask]
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr).astype(np.float64)
    X_te_s = sc.transform(X_te).astype(np.float64)
    safe_names = [_sanitize(n) for n in feature_names]

    model = xgb.XGBRegressor(
        n_estimators=n_estimators, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=random_state, n_jobs=-1, verbosity=0,
    )
    model.fit(X_tr_s, y_tr)
    dte = xgb.DMatrix(X_te_s, feature_names=safe_names)
    contribs = model.get_booster().predict(dte, pred_contribs=True)
    observed_sv = contribs[:, :-1].astype(np.float64)
    observed = float(observed_sv.mean(axis=0)[feat_idx])
    n_test = int(group_mask.sum())

    # Permutations: shuffle group membership, refit, record mean SHAP
    perm_means = []
    for p in range(n_perm):
        chosen_idx = rng.choice(len(groups), size=n_test, replace=False)
        perm_mask = np.zeros(len(groups), dtype=bool)
        perm_mask[chosen_idx] = True

        Xp_tr, yp_tr = X[~perm_mask], y[~perm_mask]
        Xp_te, yp_te = X[perm_mask], y[perm_mask]
        sc_p = StandardScaler()
        Xp_tr_s = sc_p.fit_transform(Xp_tr).astype(np.float64)
        Xp_te_s = sc_p.transform(Xp_te).astype(np.float64)
        m_p = xgb.XGBRegressor(
            n_estimators=n_estimators, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=random_state + p + 1, n_jobs=-1, verbosity=0,
        )
        m_p.fit(Xp_tr_s, yp_tr)
        dp = xgb.DMatrix(Xp_te_s, feature_names=safe_names)
        contribs_p = m_p.get_booster().predict(dp, pred_contribs=True)
        sv_p = contribs_p[:, :-1].astype(np.float64)
        perm_means.append(float(sv_p.mean(axis=0)[feat_idx]))

    perm_means = np.asarray(perm_means)
    p_val = float(np.mean(np.abs(perm_means) >= np.abs(observed)))

    return dict(
        observed=observed,
        perm_means=perm_means,
        p_value=p_val,
        significant=p_val < 0.05,
        feature=feature_of_interest,
        n_perm=n_perm,
    )


# ============================================================================
# 8. Chemical interpretations
# ============================================================================
_FEATURE_INTERPRETATIONS = {
    "sub_homo_eV": {
        "name": "Substrate HOMO Energy",
        "unit": "eV",
        "positive": "Higher HOMO → stronger nucleophile → easier ring-opening",
        "negative": "Lower HOMO → weaker nucleophile → harder ring-opening",
    },
    "sub_lumo_eV": {
        "name": "Substrate LUMO Energy",
        "unit": "eV",
        "positive": "Higher LUMO → weaker electrophilicity",
        "negative": "Lower LUMO → stronger electrophilicity",
    },
    "delta_E_HL": {
        "name": "HOMO-LUMO Gap (cat HOMO - sub LUMO)",
        "unit": "eV",
        "positive": "Larger gap → harder electron transfer → lower yield",
        "negative": "Smaller gap → easier electron transfer → higher yield",
    },
    "temperature": {
        "name": "Reaction Temperature",
        "unit": "degC",
        "positive": "Higher temperature → faster reaction kinetics",
        "negative": "Lower temperature → slower kinetics",
    },
    "pressure": {
        "name": "CO2 Pressure",
        "unit": "MPa",
        "positive": "Higher pressure → more dissolved CO2 → faster cycloaddition",
        "negative": "Lower pressure → less CO2 availability",
    },
    "time_log": {
        "name": "Reaction Time (log-scale)",
        "unit": "log(h)",
        "positive": "Longer reaction time → higher conversion",
        "negative": "Shorter reaction time → lower conversion",
    },
    "loading_log": {
        "name": "Catalyst Loading (log-scale)",
        "unit": "log(mol%)",
        "positive": "Higher loading → more active sites → faster reaction",
        "negative": "Lower loading → fewer active sites",
    },
}


def get_feature_interpretation(feature: str, signed_shap: float) -> dict:
    """Return a dict {name, unit, interpretation, direction, signed_shap}."""
    base = _FEATURE_INTERPRETATIONS.get(feature, {
        "name": feature, "unit": "",
        "positive": "N/A", "negative": "N/A",
    })
    direction = "positive" if signed_shap >= 0 else "negative"
    return {
        "feature": feature,
        "interpretation": base[direction],
        "signed_shap": float(signed_shap),
        "direction": "increases yield" if signed_shap >= 0 else "decreases yield",
    }
