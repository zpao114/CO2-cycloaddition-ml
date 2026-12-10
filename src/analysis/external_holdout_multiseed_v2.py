# -*- coding: utf-8 -*-
"""
external_holdout_multiseed_v2.py
==================================

Task B (v2) — Multi-seed stability of the external-holdout R² (PCL-AE-128 + DualANN).

The holdout is the fixed ``data_split.json`` manifest split (155 test rows) and is
identical for every seed.  The seed only changes model initialisation and the
inner early-stopping / KFold splits, so the spread across seeds measures training
stochasticity, not split variance.  (v1 reshuffled the pool per seed with a
different RNG API than ``405``; that path is gone.)

Strategy
--------
  1. Imports the canonical helper functions from ``405_external_validation.py``.
  2. Monkey-patches the module-level ``SEED`` constant so that every code
     path inside the imported functions (DualANN init, KFold inner loops,
     PCA random_state, etc.) picks up the new seed.
  3. Seeds Python / NumPy / torch RNGs, then reads the manifest holdout.
  4. Re-runs *only* the ``PCL-AE-128 + DualANN`` evaluation for the target
     seed.
  5. Reports R² mean ± SD across seeds (default 42, 2026, 9999).

Outputs
-------
``results_external_holdout/multiseed_v2_summary.csv``
    columns: seed, r2, mae, n_external
``results_external_holdout/multiseed_v2_log.txt``
    human-readable run log

Usage
-----
    python src/analysis/external_holdout_multiseed_v2.py
    python src/analysis/external_holdout_multiseed_v2.py --seeds 2026
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(os.environ.get("CO2_PROJECT_ROOT",
                                  os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ---------------------------------------------------------------------------
# Import the canonical external-validation helpers. SEED is monkey-patched
# below before each call, so the inner KFold splits (SEED + 999,
# SEED + 1000 + fold_idx, SEED + 7 + fold_idx) all derive from the new seed.
# ---------------------------------------------------------------------------
import importlib.util

from src.data_split import holdout_arrays, load_manifest  # noqa: E402

_EV_PATH = PROJECT_ROOT / "src" / "models" / "persistence" / "405_external_validation.py"
_spec = importlib.util.spec_from_file_location("ev_external_validation_v2", _EV_PATH)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)  # type: ignore[union-attr]

OUT_DIR = PROJECT_ROOT / "results_external_holdout"
OUT_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("external_holdout_multiseed_v2")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def set_global_seed(seed: int) -> None:
    """Seed Python / NumPy / PyTorch RNGs globally.

    Uses the LEGACY NumPy RNG (MT19937) — matches 405_external_validation.main().
    """
    random.seed(seed)
    np.random.seed(seed)  # legacy MT19937 — same API as 405.main()
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def manifest_train_test_split():
    """Absolute (train_idx, test_idx) of the canonical data_split.json holdout.

    The split is fixed by the manifest and identical for every seed; the seed
    only changes model initialisation and the inner early-stopping splits.
    """
    train_idx, test_idx, _ = holdout_arrays(load_manifest())
    train_idx, test_idx = sorted(train_idx), sorted(test_idx)
    assert not set(train_idx) & set(test_idx), "manifest train/test overlap"
    return train_idx, test_idx


def run_one_seed(seed: int, debug_print_split: bool = False) -> dict:
    """Train PCL-AE-128 + DualANN on the holdout split defined by ``seed``."""
    logger.info("=" * 72)
    logger.info("  [seed=%d] starting external-holdout evaluation", seed)
    logger.info("=" * 72)

    # 1. Monkey-patch SEED inside the imported module so its inner KFold splits
    #    (SEED + 999, SEED + 1000 + fold_idx, SEED + 7 + fold_idx) all derive
    #    from this seed.
    ev.SEED = seed

    # 2. Seed global RNGs before any model is built.
    set_global_seed(seed)

    # 3. Full table (absolute indices) + the manifest holdout. No in-pool reshuffle.
    X_drfp, X_xtb, y, df_clean, xtb_cols = ev.load_data(use_holdout_train=False)

    n = len(y)
    train_idx, test_idx = manifest_train_test_split()
    logger.info("  [seed=%d] table rows = %d", seed, n)
    logger.info("  [seed=%d] n_train=%d, n_test=%d",
                seed, len(train_idx), len(test_idx))

    if debug_print_split:
        logger.info("  [seed=%d] train_idx[:10]=%s", seed, train_idx[:10])
        logger.info("  [seed=%d] test_idx[:10]=%s",  seed, test_idx[:10])

    # 4. Run the FULL evaluate_on_holdout so we get the PCL-AE-128+DualANN row
    #    exactly as the canonical script reports it.
    results, records, df_pred = ev.evaluate_on_holdout(
        X_drfp, X_xtb, y, train_idx, test_idx, latent_dim=128,
    )
    pcl_dual = next(r for r in records if r["model"] == "PCL-AE-128+DualANN")

    summary = {
        "seed": seed,
        "r2": float(pcl_dual["r2"]),
        "mae": float(pcl_dual["mae"]),
        "n_external": int(len(test_idx)),
        "n_pool": int(len(train_idx)),
        "train_idx": train_idx,
        "test_idx": test_idx,
    }
    logger.info("  [seed=%d] PCL-AE-128+DualANN R²=%.4f, MAE=%.4f, n_test=%d",
                seed, summary["r2"], summary["mae"], summary["n_external"])
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multi-seed validation of the external-holdout R² "
                    "(PCL-AE-128 + DualANN) on the data_split.json holdout.",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 2026, 9999],
                   help="Random seeds to evaluate (default: 42 2026 9999).")
    p.add_argument("--verbose", action="store_true",
                   help="Enable DEBUG-level logging.")
    p.add_argument("--debug-print-split", action="store_true",
                   help="Print first-10 train/test indices for each seed.")
    return p.parse_args(argv)


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    seeds = args.seeds
    logger.info("Project root : %s", PROJECT_ROOT)
    logger.info("Output dir   : %s", OUT_DIR)
    logger.info("Seeds to run : %s", seeds)
    logger.info("Holdout      : data_split.json manifest (fixed across seeds)")

    summaries: list[dict] = []
    t0 = time.time()
    for seed in seeds:
        try:
            summaries.append(
                run_one_seed(seed, debug_print_split=args.debug_print_split)
            )
        except Exception as ex:  # noqa: BLE001
            logger.exception("[seed=%d] FAILED: %s", seed, ex)
            raise
    elapsed = time.time() - t0

    # ── Build per-seed summary CSV ──────────────────────────────────────────
    summary_df = pd.DataFrame([
        {"seed": s["seed"], "r2": s["r2"], "mae": s["mae"],
         "n_external": s["n_external"]}
        for s in summaries
    ])
    summary_csv = OUT_DIR / "multiseed_v2_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    r2_arr = np.array([s["r2"] for s in summaries], dtype=float)
    mae_arr = np.array([s["mae"] for s in summaries], dtype=float)
    r2_mean, r2_std = float(r2_arr.mean()), float(r2_arr.std(ddof=1))
    mae_mean, mae_std = float(mae_arr.mean()), float(mae_arr.std(ddof=1))

    # ── Human-readable log ─────────────────────────────────────────────────
    log_lines = [
        "=" * 72,
        "  External Holdout — Multi-Seed Validation (v2, manifest holdout)",
        "=" * 72,
        f"Model        : PCL-AE-128 + DualANN",
        f"Seeds        : {seeds}",
        f"Train rows   : {summaries[0]['n_pool']} (manifest train pool)",
        f"Holdout      : {summaries[0]['n_external']} rows, fixed by data_split.json "
        f"(same for every seed; seed varies model init only)",
        f"Total time   : {elapsed/60:.1f} min",
        "",
        f"{'seed':>8}  {'r2':>10}  {'mae':>10}  {'n_test':>8}",
        "  " + "-" * 44,
    ]
    for s in summaries:
        log_lines.append(
            f"{s['seed']:>8}  {s['r2']:>10.4f}  {s['mae']:>10.4f}  "
            f"{s['n_external']:>8d}"
        )
    log_lines += [
        "  " + "-" * 44,
        f"R²  : mean = {r2_mean:.4f}, std (ddof=1) = {r2_std:.4f}",
        f"MAE : mean = {mae_mean:.4f}, std (ddof=1) = {mae_std:.4f}",
        "",
        f"Saved: {summary_csv}",
        "=" * 72,
    ]
    log_text = "\n".join(log_lines)
    log_path = OUT_DIR / "multiseed_v2_log.txt"
    log_path.write_text(log_text + "\n", encoding="utf-8")
    logger.info("\n%s", log_text)

    # ── Console-friendly one-liner per seed ─────────────────────────────────
    print()
    print("[v2] Multi-seed PCL-AE-128+DualANN R² on the manifest holdout:")
    for s in summaries:
        print(f"  seed={s['seed']:<6}  R²={s['r2']:.4f}  "
              f"MAE={s['mae']:.4f}  n={s['n_external']}")
    print(f"  mean±SD  : R²={r2_mean:.4f}±{r2_std:.4f}  "
          f"MAE={mae_mean:.4f}±{mae_std:.4f}")
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
