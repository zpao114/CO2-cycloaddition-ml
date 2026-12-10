# CO2 Cycloaddition ML

This repository is the code, dataset and evaluation harness for our study on
machine-learning catalyst screening for CO2 / epoxide cycloaddition. The paper
is submitted to *Journal of Chemical Information and Modeling* (JCIM).

## Environment

Tested on Windows 11 with **Python 3.11.14**; the version pins in
`requirements.txt` were installed in that environment. Python 3.10 should also
work. The pipeline runs on CPU; a CUDA GPU only shortens encoder training.

```bash
pip install -r requirements.txt
```

The exact versions of the range-pinned packages (pandas, torch, rdkit, xgboost,
lightgbm) are listed at the top of `requirements.txt`.

The GFN2-xTB descriptors are already in the committed tables, so `xtb`
(`conda install -c conda-forge xtb=22.1`) is only needed to regenerate them with
`104c` / `105b`. ORCA >= 6.0 is needed only for the optional DFT cross-check
under `src/dft/`.

A quick check that the environment works (run from the repository root, no data
files needed):

```bash
python -c "import numpy as np; from src.eval_protocol.encoders import StandardAEEncoder, PCLAEEncoder; X=np.random.rand(64,32).astype('float32'); y=np.random.rand(64).astype('float32'); a=StandardAEEncoder(latent_dim=8,epochs=2,random_state=0).fit(X).transform(X); b=PCLAEEncoder(latent_dim=8,lambda_prop=0.0,epochs=2,random_state=0).fit(X,y).transform(X); print(a.shape, np.allclose(a,b))"
```

It should print `(64, 8) True`: the unsupervised baseline is the
property-co-learning autoencoder with the property term set to zero.

## Layout

**data/processed/** — Cleaned dataset used in the paper, covering 1,033 CO2
cycloaddition reactions.

**src/data/** — Data cleaning and feature generation. `101_clean.py` cleans the
Reaxys-derived reaction table, `102_smiles.py` builds reaction SMILES,
`103_drfp.py` computes the DRFP fingerprints, `104c_run_xtb_registry.py` and
`105b_xtb_sanity_v2.py` generate and sanity-check the GFN2-xTB descriptors (both
drive `104b_run_xtb_extended.py`), `107_merge_substrate_xtb.py` merges them into
one feature table, and `201_ablation.py` selects the DRFP variant. The first two
read the Reaxys export at `data/raw/CO2_cycloaddition_merged.csv`, which is not
redistributed; every step after that runs from the committed tables.

**src/data_split.py** — Defines the manifest-fixed 15 % holdout and provides the
`load_manifest` / `holdout_arrays` helpers the analysis scripts use.

**src/models/** — Model training and evaluation. `persistence/train_pcl_ae.py`
trains the property co-learning autoencoder (PCL-AE);
`persistence/401_persist_best_pipeline.py` and
`persistence/405_external_validation.py` persist the best pipeline and run
external validation. `benchmarks/301_benchmark.py` runs the main 5-fold
benchmark.

**src/eval_protocol/** — The RSEP evaluation protocol as a reusable harness
(`splits`, `encoders`, `models`, `controls`, `stats`, `audit`). It compares the
pretrain-then-freeze and per-fold-retraining strategies under identical splits,
seeds and downstream regressors, and reports the paired difference.

**src/analysis/** — The scripts that produce the numbers reported in the paper
(see the table below). They are thin drivers on top of `eval_protocol` and are
run from the repository root.

**src/dft/** — Optional DFT validation scripts: ORCA input generation and
parsing, xTB-on-DFT-geometry calibration, and the xTB-vs-DFT comparison.

**src/** (root) — Shared helper modules (`config.py`, `paths.py`,
`CO2_features.py`, `CO2_rxn.py`, `molecule.py`, `utils_features.py`,
`utils_rxn.py`, `utils_benchmark.py`, `candidate_library.py`, `data_split.py`).

**figures/** — The figures used in the paper.

**results_*/** — The result directories referenced by the paper
(`results_honest_groupkfold/`, `results_external_holdout/`,
`results_pcl_ae_fair_comparison_multiseed/`, `results_substrate_catalyst_matrix/`,
`results_eval_controls/`).

**results_pcl_ae/** — The two cached encoder outputs the analysis scripts read
instead of retraining: `pcl_ae_latent.npy` (full-dataset 128-D latent) and
`row_id.csv` (its row order).

## Reproducing the paper

All scripts read the committed modelling table
`results/results_cho_diagnostic/co2_drfp_xtb_extended.csv` (1,033 rows) and are
run from the repository root:

| Paper item | Script | Output directory |
| --- | --- | --- |
| Table 1, Section 3.1 (LOSO, 5 seeds x 5 substrates) | `src/analysis/pcl_ae_fair_comparison_multiseed.py` | `results_pcl_ae_fair_comparison_multiseed/` |
| Table S8, Section 3.2 (catalyst-class GroupKFold) | `src/analysis/honest_groupkfold_ablation.py` | `results_honest_groupkfold/` |
| Table S21 (label permutation, lambda dose-response) | `src/analysis/eval_controls_audit.py` | `results_eval_controls/` |
| LOSO prediction dump | `src/analysis/regenerate_loso_predictions.py` | `results_step7_improved_loso/` |
| Per-fold retraining baseline | `src/analysis/pcl_ae_perfold_retrain.py` | `results_pcl_ae_perfold/` (not included) |
| DRFP variant selection | `src/data/201_ablation.py` | `results_best_pipeline/` |

For example:

```bash
python src/analysis/honest_groupkfold_ablation.py
```

The GroupKFold audit reads the cached baseline table
(`results/results_si/groupkfold_v3_full_results.csv`) and the cached full-dataset
latent (`results_pcl_ae/pcl_ae_latent.npy`); both are in the repository.

The multi-seed audit is the longest run in the paper: it fits 52 encoders (2 on
the full dataset, 50 per fold). The catalyst-class GroupKFold audit fits one
encoder per (seed, fold) cell, 25 in total, and reuses each latent representation
across the four downstream models.

The numbered script names (101, 301, 705, ...) follow the internal pipeline
order. A few comments point at sibling scripts that are not part of this
repository — diagnostics, screening drivers, the figure code — and only describe
the convention the published script reproduces.

`src/config.py` reads two derived files at import time, both committed: the
lambda sweep (`results_lambda_ablation/lambda_results.csv`) and the DRFP variant
metadata (`results_best_pipeline/drfp_ablation_meta.json`). If the second file is
missing, `config` warns and falls back to the "full" DRFP variant;
`src/data/201_ablation.py` regenerates both.

## Citation

If you use this code, please cite the repository:

```bibtex
@software{co2_cycloaddition_ml,
  title  = {CO2 Cycloaddition ML},
  author = {zpao114},
  year   = {2026},
  url    = {https://github.com/zpao114/CO2-cycloaddition-ml}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
