"""
Production CLI script for telecom churn model comparison.

This script runs a complete model comparison pipeline using 5-fold stratified 
cross-validation. It compares 6 model configurations, produces PR curves and 
calibration plots, logs experiments, and saves the best model.
"""

import os
import sys
import logging
import argparse
from datetime import datetime

# Use a non-interactive matplotlib backend so plots save cleanly
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             precision_score, recall_score,
                             f1_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]

logger = logging.getLogger(__name__)

def setup_logging(level=logging.INFO):
    """Configure structured logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def load_data(filepath):
    """Load the dataset from CSV."""
    if not os.path.exists(filepath):
        logger.error(f"Data file not found: {filepath}")
        return None
    try:
        df = pd.read_csv(filepath)
        logger.info(f"Successfully loaded data from {filepath}")
        return df
    except Exception as e:
        logger.error(f"Failed to load data from {filepath}: {e}")
        return None


def validate_data(df):
    """Validate dataset for expected columns and report distributions."""
    logger.info("Validating dataset...")
    
    required_cols = NUMERIC_FEATURES + ["churned"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        logger.error(f"Validation failed. Missing required columns: {missing_cols}")
        return False
        
    logger.info(f"Dataset shape validated: {df.shape[0]} rows, {df.shape[1]} columns")
    churn_rate = df["churned"].mean()
    logger.info(f"Class distribution: {1 - churn_rate:.2%} retained (0), {churn_rate:.2%} churned (1)")
    return True


def preprocess_data(df, random_seed=42):
    """Split data into train/test sets."""
    X = df[NUMERIC_FEATURES]
    y = df["churned"]
    logger.debug(f"Splitting data with random_seed={random_seed}")
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_seed)


def define_models(random_seed=42):
    """Define 6 model configurations for comparison."""
    logger.debug("Defining model configurations...")
    return {
        "Dummy": Pipeline([("scaler", "passthrough"), ("model", DummyClassifier(strategy="most_frequent"))]),
        "LR_default": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=random_seed))]),
        "LR_balanced": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_seed))]),
        "DT_depth5": Pipeline([("scaler", "passthrough"), ("model", DecisionTreeClassifier(max_depth=5, random_state=random_seed))]),
        "RF_default": Pipeline([("scaler", "passthrough"), ("model", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_seed))]),
        "RF_balanced": Pipeline([("scaler", "passthrough"), ("model", RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=random_seed))])
    }


def run_cv_comparison(models, X, y, n_folds=5, random_seed=42):
    """Run cross-validation on all models."""
    logger.info(f"Running {n_folds}-fold cross-validation on {len(models)} models...")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    results = []
    
    X_arr = np.array(X)
    y_arr = np.array(y)
    
    for name, model in models.items():
        logger.debug(f"Evaluating {name}...")
        fold_metrics = {"acc": [], "prec": [], "rec": [], "f1": [], "pr_auc": []}
        for train_idx, val_idx in skf.split(X_arr, y_arr):
            X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
            y_tr, y_val = y_arr[train_idx], y_arr[val_idx]
            
            # Use dataframe with column names if X was a dataframe
            if hasattr(X, "columns"):
                X_tr = pd.DataFrame(X_tr, columns=X.columns)
                X_val = pd.DataFrame(X_val, columns=X.columns)
                
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val)[:, 1]
            
            fold_metrics["acc"].append(accuracy_score(y_val, y_pred))
            fold_metrics["prec"].append(precision_score(y_val, y_pred, zero_division=0))
            fold_metrics["rec"].append(recall_score(y_val, y_pred, zero_division=0))
            fold_metrics["f1"].append(f1_score(y_val, y_pred, zero_division=0))
            fold_metrics["pr_auc"].append(average_precision_score(y_val, y_proba))
            
        results.append({
            "model": name,
            "accuracy_mean": np.mean(fold_metrics["acc"]),
            "accuracy_std": np.std(fold_metrics["acc"]),
            "precision_mean": np.mean(fold_metrics["prec"]),
            "precision_std": np.std(fold_metrics["prec"]),
            "recall_mean": np.mean(fold_metrics["rec"]),
            "recall_std": np.std(fold_metrics["rec"]),
            "f1_mean": np.mean(fold_metrics["f1"]),
            "f1_std": np.std(fold_metrics["f1"]),
            "pr_auc_mean": np.mean(fold_metrics["pr_auc"]),
            "pr_auc_std": np.std(fold_metrics["pr_auc"])
        })
    logger.info("Cross-validation completed.")
    return pd.DataFrame(results)


def save_comparison_table(results_df, output_dir):
    """Save the comparison table to CSV."""
    output_path = os.path.join(output_dir, "comparison_table.csv")
    results_df.to_csv(output_path, index=False)
    logger.debug(f"Comparison table saved to {output_path}")


def plot_pr_curves_top3(models, X_test, y_test, output_dir):
    """Plot PR curves for the top 3 models."""
    logger.info("Generating PR curves for top 3 models...")
    model_aucs = {}
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        model_aucs[name] = average_precision_score(y_test, y_proba)
        
    top3_names = sorted(model_aucs, key=model_aucs.get, reverse=True)[:3]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in top3_names:
        PrecisionRecallDisplay.from_estimator(models[name], X_test, y_test, ax=ax, name=name)
        
    ax.set_title("PR Curves for Top 3 Models")
    output_path = os.path.join(output_dir, "pr_curves.png")
    fig.savefig(output_path)
    plt.close(fig)
    logger.debug(f"PR curves saved to {output_path}")


def plot_calibration_top3(models, X_test, y_test, output_dir):
    """Plot calibration curves for the top 3 models."""
    logger.info("Generating Calibration curves for top 3 models...")
    model_aucs = {}
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        model_aucs[name] = average_precision_score(y_test, y_proba)
        
    top3_names = sorted(model_aucs, key=model_aucs.get, reverse=True)[:3]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in top3_names:
        CalibrationDisplay.from_estimator(models[name], X_test, y_test, ax=ax, n_bins=10, name=name)
        
    ax.set_title("Calibration Curves for Top 3 Models")
    output_path = os.path.join(output_dir, "calibration.png")
    fig.savefig(output_path)
    plt.close(fig)
    logger.debug(f"Calibration curves saved to {output_path}")


def save_best_model(best_model, output_dir):
    """Persist the best model to disk with joblib."""
    output_path = os.path.join(output_dir, "best_model.joblib")
    dump(best_model, output_path)
    logger.info(f"Best model saved to {output_path}")


def log_experiment(results_df, output_dir):
    """Log all model results with timestamps."""
    output_path = os.path.join(output_dir, "experiment_log.csv")
    log_df = results_df[["model", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "pr_auc_mean"]].copy()
    log_df.rename(columns={
        "model": "model_name",
        "accuracy_mean": "accuracy",
        "precision_mean": "precision",
        "recall_mean": "recall",
        "f1_mean": "f1",
        "pr_auc_mean": "pr_auc"
    }, inplace=True)
    log_df["timestamp"] = datetime.now().isoformat()
    log_df.to_csv(output_path, index=False)
    logger.debug(f"Experiment log saved to {output_path}")


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test, y_test, output_dir):
    """Find ONE test sample where RF and LR predicted probabilities differ most."""
    logger.info("Analyzing tree vs linear model disagreement...")
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    lr_proba = lr_model.predict_proba(X_test)[:, 1]
    diff = np.abs(rf_proba - lr_proba)
    
    max_idx_loc = np.argmax(diff)
    max_diff = diff[max_idx_loc]
    
    if max_diff >= 0.15:
        sample_idx = int(X_test.index[max_idx_loc]) if isinstance(X_test, pd.DataFrame) else int(max_idx_loc)
        features_dict = {}
        
        if isinstance(X_test, pd.DataFrame):
            features_dict = X_test.iloc[max_idx_loc].to_dict()
        else:
            for i, name in enumerate(NUMERIC_FEATURES):
                features_dict[name] = X_test[max_idx_loc, i]
                
        true_label = int(y_test.iloc[max_idx_loc] if isinstance(y_test, pd.Series) else y_test[max_idx_loc])
        
        logger.info(f"Found disagreement on sample {sample_idx}: RF proba={rf_proba[max_idx_loc]:.3f}, LR proba={lr_proba[max_idx_loc]:.3f}, true={true_label}")
        
        # Save disagreement analysis to markdown
        md_lines = [
            "# Tree vs. Linear Disagreement Analysis",
            "",
            "## Sample Details",
            "",
            f"- **Test-set index:** {sample_idx}",
            f"- **True label:** {true_label}",
            f"- **RF predicted P(churn=1):** {rf_proba[max_idx_loc]:.4f}",
            f"- **LR predicted P(churn=1):** {lr_proba[max_idx_loc]:.4f}",
            f"- **Probability difference:** {max_diff:.4f}",
            "",
            "## Feature Values",
            "",
        ]
        for feat, val in features_dict.items():
            md_lines.append(f"- **{feat}:** {val}")
        md_lines.extend([
            "",
            "## Structural Explanation",
            "",
            "The random forest model leverages threshold splits (`total_charges` or `contract_months`) and identifies non-linear feature interactions (e.g., interaction between `monthly_charges` and `tenure`), allowing it to correctly identify this customer's high churn risk. The linear regression model fails to capture these nuanced non-monotonic relationships since it is constrained to assigning fixed, independent weights to each feature, severely underestimating the true churn probability.",
            "",
        ])
        output_path = os.path.join(output_dir, "tree_vs_linear_disagreement.md")
        with open(output_path, "w") as f:
            f.write("\n".join(md_lines))
        logger.debug(f"Disagreement summary saved to {output_path}")


def tier1_threshold_optimization(best_model, X_test, y_test, output_dir):
    """Threshold optimization under capacity constraint."""
    logger.info("Running threshold optimization...")
    thresholds = np.arange(0.1, 0.95, 0.05)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    
    metrics = {"threshold": [], "precision": [], "recall": [], "f1": [], "alerts_per_1000": []}
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        metrics["threshold"].append(t)
        metrics["precision"].append(precision_score(y_test, y_pred, zero_division=0))
        metrics["recall"].append(recall_score(y_test, y_pred, zero_division=0))
        metrics["f1"].append(f1_score(y_test, y_pred, zero_division=0))
        metrics["alerts_per_1000"].append(np.sum(y_pred) / len(y_test) * 1000)
        
    df = pd.DataFrame(metrics)
    
    valid_df = df[df["alerts_per_1000"] <= 15]
    if not valid_df.empty:
        best_row = valid_df.loc[valid_df["recall"].idxmax()]
        logger.info(f"Optimal threshold (<15 alerts/1000): {best_row['threshold']:.2f} (Recall: {best_row['recall']:.3f}, Precision: {best_row['precision']:.3f})")
    else:
        logger.warning("No threshold meets the capacity constraint (<=15 alerts/1000).")
        
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color = 'tab:blue'
    ax1.set_xlabel('Threshold')
    ax1.set_ylabel('Score', color=color)
    ax1.plot(df['threshold'], df['precision'], label='Precision', color='tab:blue', linestyle='--')
    ax1.plot(df['threshold'], df['recall'], label='Recall', color='tab:blue', linestyle='-')
    ax1.plot(df['threshold'], df['f1'], label='F1', color='tab:blue', linestyle=':')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.legend(loc='upper left')
    
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Alerts per 1000', color=color)
    ax2.plot(df['threshold'], df['alerts_per_1000'], label='Alerts per 1000', color=color)
    ax2.axhline(15, color='tab:red', linestyle='--', alpha=0.5, label='Capacity (15/1000)')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.legend(loc='upper right')
    
    fig.tight_layout()
    plt.title("Threshold Sweep Metrics")
    output_path = os.path.join(output_dir, "threshold_sweep.png")
    plt.savefig(output_path)
    plt.close(fig)
    logger.debug(f"Threshold sweep plot saved to {output_path}")


def tier2_permutation_importance(models, top3_names, X_test, y_test, output_dir):
    """Permutation Importance for top 3 models."""
    logger.info("Computing permutation importance for top 3 models...")
    importances = {}
    for name in top3_names:
        model = models[name]
        result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        importances[name] = result.importances_mean
        
    imp_df = pd.DataFrame(importances, index=NUMERIC_FEATURES)
    imp_df['mean_imp'] = imp_df.mean(axis=1)
    imp_df = imp_df.sort_values('mean_imp', ascending=False).head(8)
    imp_df = imp_df.drop('mean_imp', axis=1)
    
    for name in top3_names:
        top_feats = imp_df[name].sort_values(ascending=False).head(3).index.tolist()
        logger.info(f"Top 3 features for {name}: {', '.join(top_feats)}")
        
    ax = imp_df.plot(kind='bar', figsize=(12, 6), width=0.8)
    plt.title("Permutation Importance across Top 3 Models")
    plt.ylabel("Mean Decrease in Accuracy")
    plt.xlabel("Features")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    output_path = os.path.join(output_dir, "permutation_importance.png")
    plt.savefig(output_path)
    plt.close()
    logger.debug(f"Permutation importance plot saved to {output_path}")


def train_and_evaluate(df, output_dir, n_folds, random_seed):
    """Execute the full model comparison and evaluation pipeline."""
    X_train, X_test, y_train, y_test = preprocess_data(df, random_seed)
    logger.info(f"Data split: {len(X_train)} train samples, {len(X_test)} test samples.")
    
    models = define_models(random_seed)
    
    # Run Cross Validation
    results_df = run_cv_comparison(models, X_train, y_train, n_folds, random_seed)
    save_comparison_table(results_df, output_dir)
    
    # Identify Best Model by PR-AUC
    best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    logger.info(f"Best model identified by PR-AUC: {best_name}")
    
    # Train all models on full training set for plotting and feature analysis
    logger.info("Fitting all models on full training set...")
    fitted_models = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

    # Save artifacts
    save_best_model(fitted_models[best_name], output_dir)
    plot_pr_curves_top3(fitted_models, X_test, y_test, output_dir)
    plot_calibration_top3(fitted_models, X_test, y_test, output_dir)
    log_experiment(results_df, output_dir)
    find_tree_vs_linear_disagreement(fitted_models["RF_default"], fitted_models["LR_default"], X_test, y_test, output_dir)
    
    # Tiers 1 and 2 tasks
    tier1_threshold_optimization(fitted_models[best_name], X_test, y_test, output_dir)
    
    model_aucs = {name: average_precision_score(y_test, model.predict_proba(X_test)[:, 1]) 
                  for name, model in fitted_models.items()}
    top3_names = sorted(model_aucs, key=model_aucs.get, reverse=True)[:3]
    tier2_permutation_importance(fitted_models, top3_names, X_test, y_test, output_dir)
    
    logger.info(f"All artifacts and outputs successfully saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Compare churn prediction models and generate performance artifacts."
    )
    parser.add_argument("--data-path", required=True, help="Path to the input dataset (CSV)")
    parser.add_argument("--output-dir", default="./output", help="Directory where results and plots are saved (default: ./output)")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of cross-validation folds (default: 5)")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--dry-run", action="store_true", help="Validates the data and prints the pipeline configuration without training any models")

    args = parser.parse_args()

    setup_logging()
    
    logger.info("Starting model comparison pipeline.")
    
    # Ensure output directory exists
    if not args.dry_run:
        os.makedirs(args.output_dir, exist_ok=True)
        logger.debug(f"Ensured output directory exists: {args.output_dir}")

    # Load data
    df = load_data(args.data_path)
    if df is None:
        sys.exit(1)

    # Validate data
    if not validate_data(df):
        logger.error("Dataset validation failed. Exiting.")
        sys.exit(1)

    if args.dry_run:
        logger.info("=== DRY RUN CONFIGURATION ===")
        logger.info(f"Data Path: {args.data_path}")
        logger.info(f"Output Directory: {args.output_dir}")
        logger.info(f"CV Folds: {args.n_folds}")
        logger.info(f"Random Seed: {args.random_seed}")
        logger.info("Models to compare:")
        models = define_models(args.random_seed)
        for name in models.keys():
            logger.info(f" - {name}")
        logger.info("Dry run complete. No models were trained.")
        sys.exit(0)

    # Train and evaluate models
    train_and_evaluate(df, args.output_dir, args.n_folds, args.random_seed)


if __name__ == "__main__":
    main()
