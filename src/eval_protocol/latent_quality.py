# -*- coding: utf-8 -*-
"""
latent_quality.py
=================
Latent-quality statistics behind SI Figure S1.

For each of the two cached (pretrain-then-freeze) encoders of main-text Table 1
— Standard-AE (``train_pcl_ae_model``, ``lambda_prop=0.0``, 150 epochs) and
PCL-AE (``lambda_prop=0.2``, 150 epochs) — every latent dimension is scored
against yield, and one row per encoder is written:

    n_dims_with_|r|>0.1          dimensions whose |Pearson r| with yield > 0.1
    fraction_x                   that count / 128
    mean_|r|, max_|r|            over all 128 dimensions
    rho_yield                    Spearman rho between the mean latent code and yield
    n_dims_p<0.01                Kruskal-Wallis across catalyst families, p < 0.01
    silhouette_catalyst_family   silhouette of the latent under catalyst-family labels
    silhouette_reactant_name     silhouette of the latent under substrate labels
                                 (the substrate-separation value quoted in SI S3.4)

Both latents are read from disk; nothing is retrained. Inputs:

    results/results_cho_diagnostic/co2_drfp_xtb_extended.csv   (row order, yield)
    results_pcl_ae_fair_comparison/std_ae_cached_latent.npy
    results_pcl_ae/pcl_ae_latent.npy  +  results_pcl_ae/row_id.csv

Output:

    results_pcl_ae_fair_comparison/latent_quality_canonical.csv

The three-panel rendering of this table is shipped as
``figures/si_fig_s1_latent_quality.png``; figure code is not part of this module.

Run:
    python src/eval_protocol/latent_quality.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, pearsonr, spearmanr
from sklearn.metrics import silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_CSV = PROJECT_ROOT / "results" / "results_cho_diagnostic" / "co2_drfp_xtb_extended.csv"
STD_LATENT = PROJECT_ROOT / "results_pcl_ae_fair_comparison" / "std_ae_cached_latent.npy"
PCL_LATENT = PROJECT_ROOT / "results_pcl_ae" / "pcl_ae_latent.npy"
PCL_ROWID = PROJECT_ROOT / "results_pcl_ae" / "row_id.csv"

OUT_CSV = PROJECT_ROOT / "results_pcl_ae_fair_comparison" / "latent_quality_canonical.csv"

LATENT_DIM = 128
R_THRESHOLD = 0.1


# ---------------------------------------------------------------------------
def load_table() -> tuple[pd.DataFrame, np.ndarray]:
    """Same filters and row order as train_pcl_ae.load_features()."""
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
    df = df[df["extraction_status"] == "valid"].copy()
    df = df.dropna(subset=["yield (%)"])
    df = df[df["yield (%)"] > 0].reset_index(drop=True)
    y = df["yield (%)"].to_numpy(dtype=np.float64) / 100.0
    return df, y


def align_pcl(df: pd.DataFrame) -> np.ndarray:
    """Slice pcl_ae_latent.npy to df row order via row_id.csv (repo convention)."""
    z_all = np.load(PCL_LATENT).astype(np.float64)
    rid = pd.read_csv(PCL_ROWID)["row_id"].tolist()
    idx_map = pd.DataFrame({"row_id": rid, "z_idx": range(len(rid))})
    merged = df.merge(idx_map, on="row_id", how="left")
    if merged["z_idx"].isna().any():
        raise RuntimeError("some rows are missing from pcl_ae_latent.npy — do not proceed")
    return z_all[merged["z_idx"].to_numpy().astype(int)]


def load_std(df: pd.DataFrame) -> np.ndarray:
    """std_ae_cached_latent.npy is written in df order and carries a meta guard."""
    z = np.load(STD_LATENT).astype(np.float64)
    if z.shape != (len(df), LATENT_DIM):
        raise RuntimeError(f"cached Standard-AE latent shape {z.shape} != ({len(df)}, {LATENT_DIM})")
    return z


# ---------------------------------------------------------------------------
def per_dim_abs_r(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Pearson r| between each latent dimension and yield."""
    return np.array([abs(pearsonr(z[:, k], y)[0]) for k in range(z.shape[1])])


def quality_row(name: str, z: np.ndarray, y: np.ndarray, family: np.ndarray,
                substrate: np.ndarray) -> dict:
    abs_r = per_dim_abs_r(z, y)
    n_high = int((abs_r > R_THRESHOLD).sum())
    p_vals = np.array([
        kruskal(*[z[family == c, k] for c in np.unique(family)]).pvalue
        for k in range(z.shape[1])
    ])
    n_sig = int((p_vals < 0.01).sum())
    rho_y = float(spearmanr(z.mean(axis=1), y)[0])
    sil = float(silhouette_score(z, family))
    sil_sub = float(silhouette_score(z, substrate))
    return {
        "model": name,
        "n_dims": int(z.shape[1]),
        "n_dims_with_|r|>0.1": n_high,
        "fraction_x": n_high / z.shape[1],
        "mean_|r|": float(abs_r.mean()),
        "max_|r|": float(abs_r.max()),
        "rho_yield": rho_y,
        "reconstruction_variance_explained": float("nan"),
        "n_dims_p<0.01": n_sig,
        "fraction_y": n_sig / z.shape[1],
        "silhouette_catalyst_family": sil,
        "silhouette_reactant_name": sil_sub,
    }


# ---------------------------------------------------------------------------
def main() -> None:
    df, y = load_table()
    family = df["catalyst_system_type"].fillna("unknown").astype("category").cat.codes.to_numpy()
    substrate = df["reactant_name"].astype("category").cat.codes.to_numpy()
    print(f"rows={len(df)}  catalyst families={len(np.unique(family))}")

    z_std = load_std(df)
    z_pcl = align_pcl(df)

    rows = pd.DataFrame([
        quality_row("standard_ae", z_std, y, family, substrate),
        quality_row("pcl_ae", z_pcl, y, family, substrate),
    ])
    print(rows.to_string(index=False))
    rows.to_csv(OUT_CSV, index=False)
    print(f"CSV  -> {OUT_CSV}")


if __name__ == "__main__":
    main()
