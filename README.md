# Telecom Churn Model Comparison CLI

A production-quality command-line script to compare churn prediction models, generate performance artifacts, and log experiment results.

## Overview
This repository contains `compare_models.py`, which is a refactored version of an exploratory machine learning pipeline converted into a production CLI tool. It compares 6 different model configurations using 5-fold stratified cross validation, generates precision-recall and calibration curves, and produces a complete comparison table alongside an execution log. 

It handles data validation, structured logging, and robust artifact output generation.

## Installation & Dependencies

To run this pipeline, you need a Python environment with the following dependencies. You can install them using the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

*(Note: The main libraries required are `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and `joblib`)*

## Usage

The CLI script is built using `argparse` and accepts the following arguments:

| Argument | Type | Description |
| :--- | :--- | :--- |
| `--data-path` | **Required** | Path to the input dataset (CSV) |
| `--output-dir` | Optional | Directory where results and plots are saved (default: `./output`) |
| `--n-folds` | Optional | Number of cross-validation folds (default: 5) |
| `--random-seed` | Optional | Random seed for reproducibility (default: 42) |
| `--dry-run` | Flag | Validates the data and prints the pipeline configuration without training any models |

### Example Commands

#### 1. Dry Run (Recommended before full training)
Validates the input dataset, checks its shapes and class distributions, and outputs the pipeline configuration without performing the time-consuming model fitting phase.

```bash
python compare_models.py --data-path data/telecom_churn.csv --dry-run
```

#### 2. Normal Run with Default Settings
Executes the full pipeline using 5-fold cross validation. All artifacts (comparison tables, precision-recall plots, calibration charts, permutation importance plots, and the saved best model) will be written to the default `./output` directory.

```bash
python compare_models.py --data-path data/telecom_churn.csv
```

#### 3. Custom Run 
Run the pipeline pointing to a different output directory, using a custom random seed and 10 folds for cross validation:

```bash
python compare_models.py --data-path data/telecom_churn.csv --output-dir my_custom_results --n-folds 10 --random-seed 123
```

## Outputs

When executed normally, the script produces the following artifacts in your configured `--output-dir`:
- `comparison_table.csv`: Mean and standard deviations for all evaluated metrics across folds for each model.
- `pr_curves.png`: Precision-Recall curves comparing the top 3 models.
- `calibration.png`: Calibration curves for the top 3 models.
- `permutation_importance.png`: Feature importance chart across the top 3 models.
- `threshold_sweep.png`: Threshold optimization visualization.
- `experiment_log.csv`: A timestamped record of the model execution parameters.
- `best_model.joblib`: The serialized model with the highest PR-AUC.
- `tree_vs_linear_disagreement.md`: Sample analysis identifying where random forest and logistic regression predictions heavily diverged.
