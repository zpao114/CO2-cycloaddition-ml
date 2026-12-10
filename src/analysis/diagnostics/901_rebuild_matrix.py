# -*- coding: utf-8 -*-
"""
901_rebuild_matrix.py
=====================

Rebuild the substrate x catalyst-family diagnostic matrix and its companion
artefacts from the master table ``co2_drfp_xtb_extended.csv`` (107 output).
Everything is rebuilt from the committed modelling table.

Outputs (all in ``<project>/results_substrate_catalyst_matrix/``)
-----------------------------------------------------------------
matrix_yield_ci_5x5.csv      25 rows = 5 substrates x 5 families
                             (ionic_liquid, metal_halide, mixed_system,
                             organic_base, unknown; NOT merged).  Consumed by
                             fig_0 / fig_4 / fig_6 / fig_toc.
                             Columns: reactant, catalyst_family, n,
                             yield_mean, yield_ci_lo, yield_ci_hi
matrix_yield_ci.csv/.xlsx    same statistics with organic_base + unknown
                             merged into ``other`` (4 families)
cho_summary.csv              Cyclohexene oxide only, 4 aggregated families
                             (catalyst_system_type_agg, n, mean_yield, std_yield)
heatmap_n / heatmap_yield    .png + .pdf
per_cell_shap.csv            top-3 mean|SHAP| features per 5x5 cell
per_system_shap.csv          mean|SHAP| (features x 4 families)
per_system_shap_long.csv     long format of the above
per_system_shap_heatmap      .png + .pdf
901_substrate_catalyst_matrix_report.txt

Method notes
------------
* Cells are built on the FULL 5 x 5 grid.  Empty cells get n = 0 and NaN
  statistics; a cell with n < 2 gets its mean but NaN confidence limits.
* CI = percentile bootstrap (5000 resamples of the cell's rows, 95 %), with a
  deterministic per-cell seed derived from SEED, so reruns are reproducible.
  It is not bit-identical to the pre-1012-row file, which used another
  method.  Cells with n < 5 have CIs too wide/unstable to interpret.
* SHAP comes from ``generate_shap_for_901.py`` (leave-one-substrate-out,
  fraction units).  The file is regenerated automatically when it is missing
  or not row-aligned with the master table.  SHAP of the 701 series
  (percent units, in-sample) is deliberately NOT used.

Usage
-----
    python src/analysis/diagnostics/901_rebuild_matrix.py [--no-shap] [--regen-shap]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = os.environ.get("CO2_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import generate_shap_for_901 as gs  # noqa: E402  (same directory)

OUT_DIR = os.path.join(PROJECT_ROOT, "results_substrate_catalyst_matrix")
SHAP_CSV = gs.OUT_CSV

SUBSTRATES = ["Styrene oxide", "Epichlorohydrin", "Propylene oxide",
              "Cyclohexene oxide", "Isopropyl glycidyl ether"]
CHO = "Cyclohexene oxide"
FAMILIES_5 = ["ionic_liquid", "metal_halide", "mixed_system", "organic_base", "unknown"]
FAMILIES_4 = ["ionic_liquid", "metal_halide", "mixed_system", "other"]
MERGED_INTO_OTHER = {"organic_base", "unknown"}

N_BOOT = 5000
SEED = 2026
MIN_N_CI = 2        # n below this -> CI is NaN
MIN_N_SHAP = 20     # per-cell SHAP summary needs at least this many rows
SMALL_N = 5         # cells below this are flagged with '*' in heatmaps


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_mean_ci(x: np.ndarray, seed_parts: list[int]) -> tuple[float, float]:
    """95 % percentile bootstrap CI of the mean; NaN when n < MIN_N_CI."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < MIN_N_CI:
        return float("nan"), float("nan")
    rng = np.random.default_rng([SEED, *seed_parts])
    means = x[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def to_agg_family(s: pd.Series) -> pd.Series:
    return s.where(~s.isin(MERGED_INTO_OTHER), "other")


def build_matrix(df: pd.DataFrame, family_col: str, families: list[str]) -> pd.DataFrame:
    """Full (substrate x family) grid: n, mean and bootstrap CI of yield (%)."""
    rows = []
    for i, sub in enumerate(SUBSTRATES):
        for j, fam in enumerate(families):
            y = df.loc[(df["reactant_name"] == sub) & (df[family_col] == fam),
                       "yield (%)"].to_numpy(dtype=float)
            n = len(y)
            lo, hi = bootstrap_mean_ci(y, [i, j])
            rows.append({
                "reactant": sub, "catalyst_family": fam, "n": n,
                "yield_mean": float(y.mean()) if n else float("nan"),
                "yield_ci_lo": lo, "yield_ci_hi": hi,
            })
    out = pd.DataFrame(rows)
    assert int(out["n"].sum()) == len(df), "grid does not cover every row"
    return out


def build_cho_summary(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["reactant_name"] == CHO]
    rows = []
    for fam in FAMILIES_4:
        y = sub.loc[sub["family_agg"] == fam, "yield (%)"].to_numpy(dtype=float)
        rows.append({
            "catalyst_system_type_agg": fam, "n": len(y),
            "mean_yield": float(y.mean()) if len(y) else float("nan"),
            "std_yield": float(y.std(ddof=1)) if len(y) > 1 else float("nan"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
def _shap_aligned(sh: pd.DataFrame, df: pd.DataFrame) -> bool:
    return (
        len(sh) == len(df)
        and (sh["reactant_name"].to_numpy() == df["reactant_name"].to_numpy()).all()
        and (sh["catalyst_system_type"].to_numpy() == df["catalyst_system_type"].to_numpy()).all()
        and np.allclose(sh["actual_yield"].to_numpy(),
                        df["yield (%)"].to_numpy(dtype=float), atol=1e-6)
    )


def ensure_shap(df: pd.DataFrame, force: bool) -> pd.DataFrame:
    """Return the per-row SHAP table, (re)generating it when needed."""
    if not force and os.path.exists(SHAP_CSV):
        sh = pd.read_csv(SHAP_CSV, encoding="utf-8-sig")
        if _shap_aligned(sh, df):
            return sh
        print("[shap] existing file is not row-aligned with the master table -> regenerating")
    else:
        print("[shap] generating leave-one-substrate-out SHAP ...")
    gs.main()
    sh = pd.read_csv(SHAP_CSV, encoding="utf-8-sig")
    if not _shap_aligned(sh, df):
        raise RuntimeError("SHAP table is still not aligned with the master table")
    return sh


SHAP_META = ["row_index", "reactant_name", "catalyst_system_type",
             "actual_yield", "predicted_yield", "residual"]


def build_shap_tables(sh: pd.DataFrame):
    feats = [c for c in sh.columns if c not in SHAP_META]
    absn = sh[feats].abs()
    fam5 = sh["catalyst_system_type"]
    fam4 = to_agg_family(fam5)

    cell_rows = []
    for sub in SUBSTRATES:
        for fam in FAMILIES_5:
            m = ((sh["reactant_name"] == sub) & (fam5 == fam)).to_numpy()
            row = {"reactant": sub, "catalyst_family": fam, "n_shap": int(m.sum())}
            top = absn[m].mean().sort_values(ascending=False).head(3) \
                if m.sum() >= MIN_N_SHAP else pd.Series(dtype=float)
            for k in range(3):
                row[f"top{k+1}_feature"] = top.index[k] if k < len(top) else ""
                row[f"top{k+1}_mean_abs_shap"] = float(top.iloc[k]) if k < len(top) else float("nan")
            row["note"] = "" if m.sum() >= MIN_N_SHAP else f"n<{MIN_N_SHAP}: not summarised"
            cell_rows.append(row)
    per_cell = pd.DataFrame(cell_rows)

    per_system = pd.DataFrame(
        {fam: absn[(fam4 == fam).to_numpy()].mean() if (fam4 == fam).any()
         else pd.Series(np.nan, index=feats) for fam in FAMILIES_4})
    per_system.index.name = "feature"
    long = per_system.reset_index().melt(
        id_vars="feature", var_name="catalyst_family", value_name="mean_abs_shap")
    return per_cell, per_system, long


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _annotated_heatmap(values, labels, row_names, col_names, title, cbar_label, cmap, stem):
    arr = np.ma.masked_invalid(np.asarray(values, dtype=float))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#d9d9d9")
    fig, ax = plt.subplots(figsize=(1.6 * len(col_names) + 3.2, 0.7 * len(row_names) + 2.4))
    im = ax.imshow(arr, cmap=cm, aspect="auto")
    ax.set_xticks(range(len(col_names)))
    ax.set_xticklabels(col_names, rotation=30, ha="right")
    ax.set_yticks(range(len(row_names)))
    ax.set_yticklabels(row_names)
    vmax = np.nanmax(arr) if arr.count() else 1.0
    vmin = np.nanmin(arr) if arr.count() else 0.0
    mid = vmin + 0.6 * (vmax - vmin)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            dark = (not np.ma.is_masked(v)) and v > mid
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=9,
                    color="white" if dark else "black")
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.85)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), dpi=200)
    plt.close(fig)


def plot_matrix_heatmaps(m5: pd.DataFrame):
    n = m5.pivot(index="reactant", columns="catalyst_family", values="n") \
        .reindex(index=SUBSTRATES, columns=FAMILIES_5)
    y = m5.pivot(index="reactant", columns="catalyst_family", values="yield_mean") \
        .reindex(index=SUBSTRATES, columns=FAMILIES_5)
    n_lab = [[str(int(v)) for v in row] for row in n.to_numpy()]
    y_lab = []
    for i in range(len(SUBSTRATES)):
        row = []
        for j in range(len(FAMILIES_5)):
            v, nn = y.iat[i, j], int(n.iat[i, j])
            row.append("n/a" if np.isnan(v) else f"{v:.1f}" + ("*" if nn < SMALL_N else ""))
        y_lab.append(row)
    _annotated_heatmap(n.to_numpy(), n_lab, SUBSTRATES, FAMILIES_5,
                       "Sample size per substrate x catalyst family", "n (rows)",
                       "Blues", "heatmap_n")
    _annotated_heatmap(y.to_numpy(), y_lab, SUBSTRATES, FAMILIES_5,
                       f"Mean yield (%)  (* = n < {SMALL_N}; grey = empty)",
                       "mean yield (%)", "viridis", "heatmap_yield")


def plot_system_shap(per_system: pd.DataFrame, top_k: int = 15):
    top = per_system.mean(axis=1).sort_values(ascending=False).head(top_k).index
    sub = per_system.loc[top]
    lab = [[("n/a" if np.isnan(v) else f"{v:.3f}") for v in row] for row in sub.to_numpy()]
    _annotated_heatmap(sub.to_numpy(), lab, list(sub.index), list(sub.columns),
                       "Mean |SHAP| per catalyst family (leave-one-substrate-out, fraction units)",
                       "mean |SHAP|", "magma_r", "per_system_shap_heatmap")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(df, m5, cho, per_cell, shap_info):
    lines = ["=" * 70,
             "901 - Substrate x Catalyst Family Diagnostic Matrix (rebuild)",
             "=" * 70,
             f"Generated: {_dt.datetime.now(_dt.timezone.utc).isoformat()}",
             f"Dataset  : {gs.DATA_EXTENDED}",
             f"N total  : {len(df)} valid rows after cleaning",
             f"CI       : percentile bootstrap, {N_BOOT} resamples, seed {SEED}; "
             f"NaN when n < {MIN_N_CI}; unstable when n < {SMALL_N}",
             f"SHAP     : {shap_info}", "",
             "Mean yield (%) per cell:"]
    for r in m5.itertuples(index=False):
        if r.n == 0:
            lines.append(f"  {r.reactant:26s}| {r.catalyst_family:13s} | n={r.n:4d} | empty")
        elif np.isnan(r.yield_ci_lo):
            lines.append(f"  {r.reactant:26s}| {r.catalyst_family:13s} | n={r.n:4d} | "
                         f"{r.yield_mean:6.2f}%  CI n/a (n<{MIN_N_CI})")
        else:
            lines.append(f"  {r.reactant:26s}| {r.catalyst_family:13s} | n={r.n:4d} | "
                         f"{r.yield_mean:6.2f}%  CI[{r.yield_ci_lo:.2f}, {r.yield_ci_hi:.2f}]")
    lines += ["", f"{CHO} summary (aggregated families):"]
    for r in cho.itertuples(index=False):
        lines.append(f"  {r.catalyst_system_type_agg:14s} n={r.n:4d}  mean={r.mean_yield:.2f}  "
                     f"std={r.std_yield:.2f}" + ("   [std unreliable: n<5]" if r.n < SMALL_N else ""))
    lines += ["", f"Per-cell SHAP top-3 (cells with n_shap >= {MIN_N_SHAP}):"]
    for r in per_cell[per_cell["note"] == ""].itertuples(index=False):
        lines.append(f"  {r.reactant:26s}| {r.catalyst_family:13s} | n_shap={r.n_shap:4d} | "
                     f"{r.top1_feature} ({r.top1_mean_abs_shap:.4f}), "
                     f"{r.top2_feature} ({r.top2_mean_abs_shap:.4f}), "
                     f"{r.top3_feature} ({r.top3_mean_abs_shap:.4f})")
    with open(os.path.join(OUT_DIR, "901_substrate_catalyst_matrix_report.txt"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-shap", action="store_true",
                    help="skip all SHAP-derived artefacts")
    ap.add_argument("--regen-shap", action="store_true",
                    help="force regeneration of the SHAP table")
    ap.add_argument("--force", action="store_true",
                    help="accepted for pipeline compatibility; outputs are always overwritten")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: results_substrate_catalyst_matrix/)")
    args = ap.parse_args()

    global OUT_DIR
    if args.out_dir:
        OUT_DIR = os.path.abspath(args.out_dir)
    os.makedirs(OUT_DIR, exist_ok=True)
    df = gs.load_data()

    unknown_sub = set(df["reactant_name"]) - set(SUBSTRATES)
    unknown_fam = set(df["catalyst_system_type"].astype(str)) - set(FAMILIES_5)
    if unknown_sub or unknown_fam:
        raise ValueError(f"values outside the 5 x 5 grid would be dropped silently: "
                         f"substrates={sorted(unknown_sub)}, families={sorted(unknown_fam)}")
    df["family_agg"] = to_agg_family(df["catalyst_system_type"])
    print(f"[901] {len(df)} rows, {df['reactant_name'].nunique()} substrates")

    m5 = build_matrix(df, "catalyst_system_type", FAMILIES_5)
    m4 = build_matrix(df, "family_agg", FAMILIES_4)
    cho = build_cho_summary(df)
    assert m5.shape == (25, 6) and len(cho) == 4

    m5.to_csv(os.path.join(OUT_DIR, "matrix_yield_ci_5x5.csv"), index=False, encoding="utf-8")
    m4.to_csv(os.path.join(OUT_DIR, "matrix_yield_ci.csv"), index=False, encoding="utf-8")
    cho.to_csv(os.path.join(OUT_DIR, "cho_summary.csv"), index=False, encoding="utf-8")
    try:
        with pd.ExcelWriter(os.path.join(OUT_DIR, "matrix_yield_ci.xlsx")) as xw:
            m5.to_excel(xw, sheet_name="matrix_5x5", index=False)
            m4.to_excel(xw, sheet_name="matrix_4families", index=False)
            cho.to_excel(xw, sheet_name="cho_summary", index=False)
    except ImportError:
        print("[901] openpyxl not installed -> matrix_yield_ci.xlsx skipped")
    plot_matrix_heatmaps(m5)

    sparse = m5[m5["n"] < SMALL_N]
    print(f"[901] cells with n < {SMALL_N}: "
          + ", ".join(f"{r.reactant}/{r.catalyst_family}(n={r.n})" for r in sparse.itertuples()))

    per_cell = pd.DataFrame(columns=["note", "reactant", "catalyst_family"])
    if args.no_shap:
        shap_info = "skipped (--no-shap)"
    else:
        sh = ensure_shap(df, args.regen_shap)
        per_cell, per_system, long = build_shap_tables(sh)
        per_cell.to_csv(os.path.join(OUT_DIR, "per_cell_shap.csv"), index=False, encoding="utf-8")
        per_system.to_csv(os.path.join(OUT_DIR, "per_system_shap.csv"), encoding="utf-8")
        long.to_csv(os.path.join(OUT_DIR, "per_system_shap_long.csv"), index=False, encoding="utf-8")
        plot_system_shap(per_system)
        shap_info = os.path.relpath(SHAP_CSV, PROJECT_ROOT) + " (leave-one-substrate-out, fraction units)"

    write_report(df, m5, cho, per_cell, shap_info)
    print(f"[901] done -> {OUT_DIR}")


if __name__ == "__main__":
    main()
