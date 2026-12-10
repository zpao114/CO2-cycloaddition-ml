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

**One Standard-AE, one definition.** Throughout the paper, Standard-AE means
`train_pcl_ae_model(..., lambda_prop=0.0)` at `PCL_AE_EPOCHS` (150) epochs, i.e.
the same network, loss and budget as PCL-AE with the supervision term switched
off; its cached full-data latent is
`results_pcl_ae_fair_comparison/std_ae_cached_latent.npy`. `nets.StandardAE` /
`train_standard_ae_model` (a separate MSE reconstruction network, 100 epochs)
and the `results_pcl_ae/standard_ae_latent.npy` it writes belong to the early
DRFP-reduction scans and are **not** the paper's control arm. SI Figure S1 is
scored from the two cached latents above by
`src/eval_protocol/latent_quality.py`, which writes
`results_pcl_ae_fair_comparison/latent_quality_canonical.csv`. The rendered
panel is shipped as `figures/si_fig_s1_latent_quality.png`.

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
benchmark; the other scripts in `benchmarks/` are the SHAP control and
statistical-test drivers behind Tables S12-S14, S17 and S19-S20.

**src/eval_protocol/** — The RSEP evaluation protocol as a reusable harness
(`splits`, `encoders`, `models`, `controls`, `stats`, `audit`). It compares the
pretrain-then-freeze and per-fold-retraining strategies under identical splits,
seeds and downstream regressors, and reports the paired difference.

**src/analysis/** — The scripts that produce the numbers reported in the paper
(see the table below). They are thin drivers on top of `eval_protocol` and are
run from the repository root. `diagnostics/901_rebuild_matrix.py` builds Table
S2, `loso/701_per_substrate_shap_v2.py` builds Table S18, `loso/700_loso_lomo_cv.py`
builds Table S7, and `yield_bin_decomposition.py` builds Table S15.

**src/ci_artifacts/** — The two control generators: Y-randomization (Table S16)
and the year-based OOD split (Table S23).

**src/dft/** — DFT validation: ORCA input generation and parsing, xTB-on-DFT-geometry
calibration, and the xTB-vs-DFT comparison. `520_si_dft_tables.py` builds the three
SI DFT tables from the archived outputs (see the note under the table below).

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
| Table S2 (5x5 substrate x catalyst-system matrix) | `src/analysis/diagnostics/901_rebuild_matrix.py` | `results_substrate_catalyst_matrix/` |
| Tables S3-S4 (lambda scan, DRFP variant ablation) | `src/data/201_ablation.py` | `results_lambda_ablation/`, `results_best_pipeline/` |
| Table S7 (protocol comparison matrix) | `src/analysis/loso/700_loso_lomo_cv.py` | `results_step4/` |
| Table S8, Section 3.2 (catalyst-class GroupKFold) | `src/analysis/honest_groupkfold_ablation.py` | `results_honest_groupkfold/` |
| Table S12 (catalyst-type SHAP control) | `src/models/benchmarks/808_catalyst_control.py` | `results/results_shap_comprehensive/catalyst_control/` |
| Tables S13-S14 (temperature and condition control) | `src/models/benchmarks/809_condition_control.py` | `results/results_shap_comprehensive/condition_control/` |
| Table S15 (per-yield-bin decomposition) | `src/analysis/yield_bin_decomposition.py` | `results/results_si/` |
| OOF bootstrap behind Table S15 | `src/analysis/diagnostics/903b_rebuild_ml_bootstrap.py` | `data/processed/` |
| Table S16 (Y-randomization) | `src/ci_artifacts/generate_y_randomization_v4_100perm.py` | `results/results_y_randomization_v4_100perm/` |
| Table S17 (5x2 CV, Wilcoxon signed-rank) | `src/models/benchmarks/304_statistical_significance.py` | `results_statistical_test/` |
| Table S18 (per-substrate bootstrap SHAP) | `src/analysis/loso/701_per_substrate_shap_v2.py` | `results_step4_5_v2/per_substrate_shap_v2/` |
| Tables S19-S20 (cross-model substrate contrast) | `src/models/benchmarks/807_cross_model_shap.py` | `results/results_shap_comprehensive/cross_model/` |
| Table S21 (label permutation, lambda dose-response) | `src/analysis/eval_controls_audit.py` | `results_eval_controls/` |
| Table S22 (external holdout, 3 seeds) | `src/analysis/external_holdout_multiseed_v2.py` | `results_external_holdout/` |
| Table S23 (year-based OOD split) | `src/ci_artifacts/generate_year_ood_benchmark.py` | `results/results_si/` |
| Table S24 (GFN2-xTB vs B3LYP calibration) | `src/dft/520_si_dft_tables.py --table s24` | `dft_validation/results/` |
| Table S25 (TS convergence, 5 substrates) | `src/dft/520_si_dft_tables.py --table s25` | `dft_validation/results/` |
| Table S26 (B3LYP single points) | `src/dft/520_si_dft_tables.py --table s26` | `dft_validation/results/` |
| LOSO prediction dump | `src/analysis/regenerate_loso_predictions.py` | `results_step7_improved_loso/` |
| Per-fold retraining baseline | `src/analysis/pcl_ae_perfold_retrain.py` | `results_pcl_ae_perfold/` (not included) |

Two rows depend on data that is archived rather than redistributed, and the
scripts say so where it applies:

- Table S23 needs the publication years of each reaction, which come from the
  Reaxys export (`data/raw/`); the split table itself is committed.
- Table S25, and the per-molecule inputs behind Tables S24 and S26, come from
  the ORCA 6.1 and GFN2-xTB output files in `dft_validation/` (about 190 MB).
  `520_si_dft_tables.py` parses them where that archive is available and writes
  the three summary tables; those summaries are committed, so the numbers in
  the SI can be checked without the archive.

Table S15 is assembled by `yield_bin_decomposition.py` from
`data/processed/ML_bootstrap_ci_results.csv` and from the committed LOSO
predictions. The bootstrap table is written by
`src/analysis/diagnostics/903b_rebuild_ml_bootstrap.py`; its seed is fixed, so a
re-run reproduces the committed values.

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
order, so a gap in the numbering is normal. A handful of comments name drivers
that are not part of this release — `104_run_xtb.py`, `106b_merge_xtb_v2.py`,
`705_improved_loso.py`, `generate_si_s3_benchmark_full_v3_1.py` and the figure
code — when explaining where a cached table comes from or which convention a
published script reproduces. Every table those drivers produced is committed, so
no result in the paper depends on a file that is missing here.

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
