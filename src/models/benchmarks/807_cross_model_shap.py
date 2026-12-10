# -*- coding: utf-8 -*-
"""
807_cross_model_shap.py
=======================
CHO contrast in the sub_homo_eV SHAP attribution, checked on XGBoost and RF.

Claim under test
----------------
Under leave-one-substrate-out (LOSO) the mean SHAP of ``sub_homo_eV`` on CHO is
about zero, whereas on the four terminal epoxides it is clearly positive
(+0.02 .. +0.04).  This script asks whether that CONTRAST is reproducible and
what it depends on.  It does not claim a negative (sign-reversed) SHAP for CHO.

Protocol
--------
1. LOSO x {XGB, RF}, ``--n-seeds`` seeds averaged: mean SHAP per substrate.
2. Retrain-bootstrap (``--n-boot``): resample the TRAINING rows of every LOSO
   split, refit, and record
       D = mean(terminal SHAP) - SHAP(CHO)
   for sub_homo_eV and for the whole substrate-level descriptor block
   (sub_homo/lumo/gap/dipole, global_hardness).  Those five columns take only
   five distinct values and are collinear, so SHAP is split between them
   arbitrarily; the block sum is the identifiable quantity.
3. CHO-removed control: repeat LOSO on the four terminal substrates only.  If
   the terminal-substrate SHAP collapses to ~0, the positive value in (1)
   depends on CHO being present in training as the low-yield, high-HOMO anchor.

Reading the result
------------------
sub_homo_eV is constant inside each substrate, so within the pool it is a
substrate label.  A positive D therefore says "the model cannot extrapolate the
CHO anchor", the same failure that makes LOSO R2 on CHO negative.  It is not
evidence of a distinct HOMO mechanism.

Outputs  (results/results_shap_comprehensive/cross_model/)
-------
cross_model_shap_summary.csv   mean SHAP per (substrate, model, feature), LOSO
cho_contrast.csv               CHO vs terminal SHAP and D with bootstrap CI
cho_removed_control.csv        terminal SHAP with vs without CHO in training
contrast_bootstrap_draws.csv   raw bootstrap draws
fig_cross_model_sub_homo.png

CLI
---
    python 807_cross_model_shap.py [--n-boot 200] [--n-seeds 5] [--force]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Path bootstrap ───────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parents[1]
for _p in (_SCRIPT_DIR, _SCRIPT_DIR.parent):  # src/models, src
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent  # repo root
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from paths import RESULTS_DIR                       # noqa: E402
sys.path.insert(0, str(_SCRIPT_DIR / "benchmarks"))  # noqa: E402
from _shap_infra import (                           # noqa: E402
    SUBSTRATE_ORDER, CHO_NAME, TERMINAL_NAMES,
    load_X_y_groups, compute_group_shap, contrast_bootstrap,
    substrate_level_cols, short_label, logger,
)

OUT_DIR = RESULTS_DIR / "results_shap_comprehensive" / "cross_model"
os.makedirs(OUT_DIR, exist_ok=True)

# n_est: trees / boosting rounds for the LOSO fits; n_est_boot: for the bootstrap
# refits (RF uses fewer trees there to keep the 5 x n_boot refits affordable).
MODELS = {
    "XGB": dict(model_type="xgb", n_est=500, n_est_boot=500),
    "RF":  dict(model_type="rf",  n_est=500, n_est_boot=100),
}


def _loso(X, y, groups, feat_names, mask_keep, subs, cfg, n_seeds):
    """LOSO over ``subs`` inside the rows ``mask_keep``; seed-averaged SHAP."""
    Xk, yk, gk = X[mask_keep], y[mask_keep], groups[mask_keep]
    out = {}
    for s in subs:
        te = gk == s
        runs = [
            compute_group_shap(
                Xk, yk, te, feat_names, n_estimators=cfg["n_est"],
                random_state=seed, model_type=cfg["model_type"],
            )
            for seed in range(n_seeds)
        ]
        out[s] = dict(
            shap_mean=np.mean([r["shap_mean"] for r in runs], axis=0),
            shap_std=np.mean([r["shap_std"] for r in runs], axis=0),
            r2=float(np.mean([r["r2"] for r in runs])),
            n_test=runs[0]["n_test"],
        )
    return out


def _summarise(draws: pd.DataFrame, model: str) -> list[dict]:
    rows = []
    for tag in ("homo", "block"):
        c, t, d = draws[f"cho_{tag}"], draws[f"term_{tag}"], draws[f"D_{tag}"]
        q = lambda v: np.percentile(v, [2.5, 97.5])
        rows.append(dict(
            model=model,
            quantity="sub_homo_eV" if tag == "homo" else "substrate_level_block",
            cho_mean=c.mean(), cho_lo=q(c)[0], cho_hi=q(c)[1],
            terminal_mean=t.mean(), terminal_lo=q(t)[0], terminal_hi=q(t)[1],
            D_mean=d.mean(), D_lo=q(d)[0], D_hi=q(d)[1],
            share_D_positive=float((d > 0).mean()), n_boot=len(d),
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description="807 CHO contrast across models")
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if outputs exist")
    args = parser.parse_args()

    contrast_csv = OUT_DIR / "cho_contrast.csv"
    if contrast_csv.exists() and not args.force:
        logger.info("Outputs exist; skipping (use --force to re-run)")
        return

    X, y, groups, feat_names, _ = load_X_y_groups()
    groups = np.asarray(groups)
    fi = feat_names.index("sub_homo_eV")
    block = substrate_level_cols(X, groups)
    logger.info("Substrate-level columns: %s", [feat_names[j] for j in block])

    all_rows = np.ones(len(y), dtype=bool)
    no_cho = groups != CHO_NAME

    summary, contrast_rows, control_rows, draws_all = [], [], [], []
    loso, control = {}, {}

    for name, cfg in MODELS.items():
        logger.info("[%s] LOSO, %d seeds", name, args.n_seeds)
        loso[name] = _loso(X, y, groups, feat_names, all_rows, SUBSTRATE_ORDER, cfg, args.n_seeds)
        for s, r in loso[name].items():
            for i, f in enumerate(feat_names):
                summary.append(dict(
                    substrate=s, model=name, feature=f,
                    shap_mean=float(r["shap_mean"][i]), shap_std=float(r["shap_std"][i]),
                    r2=r["r2"], n_test=r["n_test"],
                ))
            logger.info("  %-26s homo %+.4f  block %+.4f  R2 %+.3f", s,
                        r["shap_mean"][fi], r["shap_mean"][block].sum(), r["r2"])

        logger.info("[%s] CHO-removed control", name)
        control[name] = _loso(X, y, groups, feat_names, no_cho, TERMINAL_NAMES, cfg, args.n_seeds)
        for s in TERMINAL_NAMES:
            a, b = loso[name][s]["shap_mean"], control[name][s]["shap_mean"]
            control_rows.append(dict(
                model=name, substrate=s,
                homo_with_cho=float(a[fi]), homo_without_cho=float(b[fi]),
                block_with_cho=float(a[block].sum()), block_without_cho=float(b[block].sum()),
            ))

        logger.info("[%s] retrain-bootstrap, n_boot=%d", name, args.n_boot)
        d = contrast_bootstrap(
            X, y, groups, feat_names, model_type=cfg["model_type"],
            n_boot=args.n_boot, n_estimators=cfg["n_est_boot"],
        )
        d.insert(0, "model", name)
        draws_all.append(d)
        contrast_rows += _summarise(d, name)
        h = contrast_rows[-2]
        logger.info("  D(sub_homo_eV) = %+.4f [%+.4f, %+.4f], D>0 in %.0f%% of draws",
                    h["D_mean"], h["D_lo"], h["D_hi"], 100 * h["share_D_positive"])

    pd.DataFrame(summary).to_csv(OUT_DIR / "cross_model_shap_summary.csv", index=False)
    pd.DataFrame(control_rows).to_csv(OUT_DIR / "cho_removed_control.csv", index=False)
    pd.concat(draws_all).to_csv(OUT_DIR / "contrast_bootstrap_draws.csv", index=False)
    contrast_df = pd.DataFrame(contrast_rows)
    contrast_df.to_csv(contrast_csv, index=False)

    _plot(loso, control, contrast_df, fi, OUT_DIR / "fig_cross_model_sub_homo.png")
    logger.info("All done. Results in %s", OUT_DIR)


def _plot(loso, control, contrast_df, fi, path):
    fig, axes = plt.subplots(1, len(loso), figsize=(6.5 * len(loso), 4.6), sharey=True)
    x = np.arange(len(SUBSTRATE_ORDER))
    w = 0.38
    for ax, model in zip(np.atleast_1d(axes), loso):
        with_cho = [loso[model][s]["shap_mean"][fi] for s in SUBSTRATE_ORDER]
        without = [control[model][s]["shap_mean"][fi] if s in control[model] else np.nan
                   for s in SUBSTRATE_ORDER]
        ax.bar(x - w / 2, with_cho, w, color="steelblue", edgecolor="black",
               label="all substrates in training")
        ax.bar(x + w / 2, without, w, color="lightgray", edgecolor="black", hatch="//",
               label="CHO removed from training")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([short_label(s) for s in SUBSTRATE_ORDER], rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.3)
        r = contrast_df[(contrast_df.model == model) & (contrast_df.quantity == "sub_homo_eV")].iloc[0]
        ax.set_title(f"{model}   D = {r.D_mean:+.3f} [{r.D_lo:+.3f}, {r.D_hi:+.3f}]")
    np.atleast_1d(axes)[0].set_ylabel("mean SHAP of sub_homo_eV (held-out substrate)")
    np.atleast_1d(axes)[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("LOSO SHAP of sub_homo_eV: CHO vs terminal epoxides "
                 "(D = terminal mean - CHO, retrain-bootstrap 95% CI)", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


if __name__ == "__main__":
    sys.exit(main())
