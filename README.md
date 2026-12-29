## Research & Analysis Pipeline

The scripts below reproduce the data curation, ablation, cross-family transfer, 3D precipitate modelling, conformal calibration, active learning, and external blind-test analyses reported in the manuscript.

### Script Overview

| File | Description | Key Outputs |
| :--- | :--- | :--- |
| `features.py` | Shared module for dataset sanitization, 12-element and processing schemas, Hume-Rothery / CALPHAD / constitutive feature builders (`M0`–`M3`), and alloy-family assignment. | Imported by pipeline scripts |
| `run_stage_masking_and_cv.py` | Controlled stage-masking ablation on A1, equal-sample-size (`Matched-N`) benchmark (A1 vs. Main DB B), process-completeness CV (A1/A3/B), nested `M0`–`M3` ablation, and composition-grouped CV. | 5 CV & ablation CSV tables (`./outputs/cv`) |
| `run_loso_transfer.py` | Modular leave-one-system-out (LOSO) cross-family transfer across A1 and A2 (`M0`–`M3`, `M3-transfer`, process-only, single-tier drop ablations) and normalized 5-NN domain-shift diagnostics. | `table_modular_loso_all_targets.csv`, `table_domain_alignment_loso.csv` |
| `nie_orowan_3d_mc.py` | Standalone analytical Nie–Orowan basal-slip sweep (640-point grid), TEM dimension checks, and 3D periodic RSA Monte Carlo `(0001)` sectioning with periodic Delaunay edge gaps (rods vs. three-variant prismatic plates). | 5 analytical & MC CSV tables (`./outputs/orowan_mc`) |
| `run_conformal_and_al.py` | Multi-output Optuna Bayesian HPO (40 trials), repeated 3×5 CV, group-aware split conformal calibration (`GJ90`/`GJ80`/marginal), ECE comparison (raw XGBoost vs. conformal vs. Matérn 5/2 GPR), LOSO coverage, and 100-step exact 2D-EHVI active learning. | `conformal_summary.json`, conformal & LOSO coverage CSVs |
| `run_hybrid_and_blind_test.py` | Trains the 25-member XGBoost ensemble and 15-member Ridge-residual Hybrid surrogate on A1, then evaluates paper-level blind-test accuracy and conformal coverage across withheld publications and alloy families. | `table_external_blind_test_metrics.csv`, `external_blind_test_predictions.csv` |
| `llm_extraction_spec.py` | Exports the exact LLM prompt template (`nvidia/nemotron-3.5-super-vl-120b-a12b`), strict JSON Schema, and programmatic QC gates used to curate the 47-record / 13-DOI external blind-test set. | `extraction_prompt.txt`, `record_schema.json`, `qc_gates.json` |

### Requirements

```bash
pip install "numpy>=1.24" "pandas>=2.0" "scipy>=1.11" "scikit-learn>=1.4" "xgboost>=2.0" "optuna>=3.5"
```

### Usage

Place the curated input CSVs (`Subset_A1_with_CALPHAD_final.csv`, `Subset_A2_with_CALPHAD_final.csv`, `Subset_A3.csv`, `Main_DB_B.csv`, and `Independent_External_A1.csv`) inside `./data`, then run:

```bash
# 1. Stage-masking ablation, matched-N benchmark, and M0-M3 cross-validation
python run_stage_masking_and_cv.py --data-dir ./data --out-dir ./outputs/cv

# 2. Modular LOSO transfer and 5-NN domain-shift audit
python run_loso_transfer.py --data-dir ./data --out-dir ./outputs/loso

# 3. Analytical Nie-Orowan grid and 3D periodic basal-plane Monte Carlo (standalone, no data required)
python nie_orowan_3d_mc.py --out-dir ./outputs/orowan_mc

# 4. Bayesian HPO, group-aware conformal calibration, and 2D-EHVI active learning
#    (Add --skip-al to omit the 100-step active-learning benchmark for faster execution)
python run_conformal_and_al.py --data-dir ./data --out-dir ./outputs/conformal

# 5. Dual-surrogate training and external paper-level blind test (uses Step 4 JSON output)
python run_hybrid_and_blind_test.py \
  --data-dir ./data \
  --external-csv ./data/Independent_External_A1.csv \
  --conformal-json ./outputs/conformal/conformal_summary.json \
  --out-dir ./outputs/blind_test

# 6. Export LLM literature-mining prompt, JSON Schema, and QC gate definitions (standalone)
python llm_extraction_spec.py --export-dir ./outputs/llm_spec
```
