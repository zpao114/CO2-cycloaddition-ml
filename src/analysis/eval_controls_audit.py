# -*- coding: utf-8 -*-
"""
eval_controls_audit.py
======================
Runs the three diagnostics of ``eval_protocol`` on the real data.

  audit      near-duplicate share + lookup baseline for random-KFold / GroupKFold / LOSO
  labelperm  label-permutation control of Delta_label (LOSO, PCL-AE, DRFP + xTB block)
  dose       Delta_label vs lambda (lambda = 0 must give exactly 0)

Authority: this script produces Delta_label (frozen vs transductive_x; a
mechanism control, NOT Delta_protocol).  It must not emit Delta_protocol; the
single producer of Delta_protocol is pcl_ae_fair_comparison_multiseed.py.

Outputs -> results_eval_controls/
    audit_per_split.csv, audit_pooled.csv
    label_permutation.csv / label_permutation_summary.json
    lambda_dose_response.csv / lambda_dose_response_summary.json

Usage
-----
    python src/analysis/eval_controls_audit.py --what audit
    python src/analysis/eval_controls_audit.py --what labelperm dose --quick
    python src/analysis/eval_controls_audit.py --what all
``--quick`` = 2 seeds-free smoke settings (few epochs, few permutations); the
numbers are NOT for the paper.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import BEST_LAMBDA_PROP, BEST_LATENT_DIM  # noqa: E402
from eval_protocol import (  # noqa: E402
    PCLAEEncoder, group_kfold_manifest, loso_manifest, make_row_ids,
    stratified_kfold_manifest,
)
from eval_protocol.audit import near_duplicate_audit  # noqa: E402
from eval_protocol.controls import label_permutation_control, lambda_dose_response  # noqa: E402
from eval_protocol.features import (  # noqa: E402
    NUMERIC_FEATURE_COLS, FoldImputer, select_numeric_features,
)
from eval_protocol.models import make_tree_model  # noqa: E402
from utils_rxn import read_drfp  # noqa: E402

DATA_CSV = ROOT / "results" / "results_cho_diagnostic" / "co2_drfp_xtb_extended.csv"
OUT = ROOT / "results_eval_controls"
OUT.mkdir(parents=True, exist_ok=True)


def load():
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
    df = df[df["extraction_status"] == "valid"].dropna(subset=["yield (%)"])
    df = df[df["yield (%)"] > 0].reset_index(drop=True)
    drfp = np.stack([
        (lambda fp: fp.astype(np.float32) if fp is not None and fp.size else np.zeros(2048, np.float32))(read_drfp(s))
        for s in df["drfp"]
    ])
    # Auxiliary block: train-fold imputation is not available inside the generic
    # harness, so use the column-wise *global* median ONLY for these diagnostics
    # (documented; the missing share is reported in the summary).
    aux_raw = select_numeric_features(df, warn_extra=False).to_numpy(np.float64)
    miss_frac = float(np.isnan(aux_raw).mean())
    aux = FoldImputer(NUMERIC_FEATURE_COLS).fit(aux_raw).transform(aux_raw).astype(np.float32)
    y = (df["yield (%)"].to_numpy(np.float32) / 100.0)
    ids = make_row_ids(df, ["reactant_name", "product_name", "yield (%)"])
    return df, drfp, aux, y, ids, miss_frac


def run_audit(df, y, ids):
    subs = df["reactant_name"].astype(str).to_numpy()
    cats = df["catalyst_system_type"].fillna("unknown").astype(str).to_numpy()
    mans = {
        "RandomKFold(5)": stratified_kfold_manifest(ids, y, n_splits=5, seed=0),
        "GroupKFold(catalyst_type,5)": group_kfold_manifest(ids, cats, n_splits=5, seed=0),
        "LOSO": loso_manifest(ids, subs, min_test=10),
    }
    per, pooled = [], []
    for name, m in mans.items():
        rep = near_duplicate_audit(df, y, m.resolve(ids))
        a = rep["per_split"].assign(protocol=name)
        b = rep["pooled"].assign(protocol=name)
        per.append(a); pooled.append(b)
    per = pd.concat(per, ignore_index=True); pooled = pd.concat(pooled, ignore_index=True)
    per.to_csv(OUT / "audit_per_split.csv", index=False, encoding="utf-8-sig")
    pooled.to_csv(OUT / "audit_pooled.csv", index=False, encoding="utf-8-sig")
    print(pooled.pivot(index="protocol", columns="key", values="dup_share").round(3).to_string())
    print(pooled.pivot(index="protocol", columns="key", values="lookup_r2_mean").round(3).to_string())
    return pooled


def _make_cv(df, y, ids):
    subs = df["reactant_name"].astype(str).to_numpy()
    return loso_manifest(ids, subs, min_test=10).resolve(ids), subs


def run_labelperm(df, drfp, aux, y, ids, quick, device):
    splits, subs = _make_cv(df, y, ids)
    epochs = 3 if quick else 60
    # add-one smoothed p has floor 1/(n_perm+1): 10 perms can never reach p < 0.05.
    # The shuffle itself supplies the null, so one seed is enough.
    n_perm = 2 if quick else 20
    seeds = (0,)
    enc = lambda s: PCLAEEncoder(latent_dim=int(BEST_LATENT_DIM), lambda_prop=float(BEST_LAMBDA_PROP),
                                 epochs=epochs, random_state=s, device=device, standardize_input=True)
    reg = lambda s: make_tree_model("XGB", seed=s)
    t0 = time.time()
    out = label_permutation_control(drfp, aux, y, splits, enc, reg, seeds=seeds, n_perm=n_perm)
    out["perm"].to_csv(OUT / "label_permutation.csv", index=False, encoding="utf-8-sig")
    summ = {k: v for k, v in out.items() if k != "perm"}
    summ.update(lambda_prop=float(BEST_LAMBDA_PROP), epochs=epochs, seeds=list(seeds),
                quick=bool(quick), seconds=round(time.time() - t0, 1))
    (OUT / "label_permutation_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


def run_dose(df, drfp, aux, y, ids, quick, device):
    splits, _ = _make_cv(df, y, ids)
    epochs = 3 if quick else 60
    seeds = (0,) if quick else (0, 1, 2)
    lams = (0.0, 50.0, float(BEST_LAMBDA_PROP)) if quick else (0.0, 10.0, 50.0, float(BEST_LAMBDA_PROP), 500.0)
    enc = lambda lam, s: PCLAEEncoder(latent_dim=int(BEST_LATENT_DIM), lambda_prop=lam, epochs=epochs,
                                      random_state=s, device=device, standardize_input=True)
    reg = lambda s: make_tree_model("XGB", seed=s)
    t0 = time.time()
    out = lambda_dose_response(drfp, aux, y, splits, enc, reg, lambdas=lams, seeds=seeds)
    out["table"].to_csv(OUT / "lambda_dose_response.csv", index=False, encoding="utf-8-sig")
    summ = {"trend": out["trend"], "delta_label_at_lambda0": out["delta_label_at_lambda0"],
            "epochs": epochs, "seeds": list(seeds), "quick": bool(quick),
            "seconds": round(time.time() - t0, 1)}
    (OUT / "lambda_dose_response_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(out["table"].round(4).to_string(index=False)); print(summ)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", nargs="+", default=["audit"], choices=["audit", "labelperm", "dose", "all"])
    ap.add_argument("--quick", action="store_true", help="smoke settings, numbers not for the paper")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    what = {"audit", "labelperm", "dose"} if "all" in a.what else set(a.what)
    df, drfp, aux, y, ids, miss = load()
    print(f"n={len(df)}  drfp={drfp.shape}  aux={aux.shape}  aux_missing_frac={miss:.3f}")
    if "audit" in what:
        run_audit(df, y, ids)
    if "labelperm" in what:
        run_labelperm(df, drfp, aux, y, ids, a.quick, a.device)
    if "dose" in what:
        run_dose(df, drfp, aux, y, ids, a.quick, a.device)


if __name__ == "__main__":
    main()
