import os
import yaml
import numpy as np
import pandas as pd
from datetime import datetime
from joblib import dump
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             precision_score, recall_score, f1_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibrationDisplay

# Model Registry Pattern
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

MODEL_REGISTRY = {
    "DummyClassifier": DummyClassifier,
    "LogisticRegression": LogisticRegression,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier
}

class ModelSelector:
    def __init__(self, config_path):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        base_output_dir = self.config.get("output_dir", "results_tier3")
        experiment_name = self.config.get("experiment_name", "experiment")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = os.path.join(base_output_dir, f"{experiment_name}_{timestamp}")
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_data(self):
        data_cfg = self.config["data"]
        df = pd.read_csv(data_cfg["filepath"])
        features = data_cfg["numeric_features"]
        target = data_cfg["target"]
        
        X = df[features]
        y = df[target]
        
        return train_test_split(
            X, y, 
            test_size=data_cfg.get("test_size", 0.2), 
            stratify=y, 
            random_state=data_cfg.get("random_state", 42)
        )
        
    def build_pipelines(self):
        pipelines = {}
        for model_cfg in self.config["models"]:
            name = model_cfg["name"]
            model_class_str = model_cfg["type"]
            params = model_cfg.get("params", {})
            requires_scaling = model_cfg.get("requires_scaling", False)
            
            if model_class_str not in MODEL_REGISTRY:
                raise ValueError(f"Model type {model_class_str} not in registry.")
                
            model_class = MODEL_REGISTRY[model_class_str]
            model = model_class(**params)
            
            scaler = StandardScaler() if requires_scaling else "passthrough"
            pipelines[name] = Pipeline([("scaler", scaler), ("model", model)])
            
        return pipelines

    def run_cv(self, pipelines, X_train, y_train):
        cv_cfg = self.config.get("cv", {"n_splits": 5, "random_state": 42})
        skf = StratifiedKFold(n_splits=cv_cfg["n_splits"], shuffle=True, random_state=cv_cfg["random_state"])
        
        results = []
        X_arr = np.array(X_train)
        y_arr = np.array(y_train)
        
        for name, pipeline in pipelines.items():
            print(f"Evaluating {name}...")
            fold_metrics = {"acc": [], "prec": [], "rec": [], "f1": [], "pr_auc": []}
            for train_idx, val_idx in skf.split(X_arr, y_arr):
                X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
                y_tr, y_val = y_arr[train_idx], y_arr[val_idx]
                
                if hasattr(X_train, "columns"):
                    X_tr = pd.DataFrame(X_tr, columns=X_train.columns)
                    X_val = pd.DataFrame(X_val, columns=X_train.columns)
                    
                pipeline.fit(X_tr, y_tr)
                y_pred = pipeline.predict(X_val)
                y_proba = pipeline.predict_proba(X_val)[:, 1]
                
                fold_metrics["acc"].append(accuracy_score(y_val, y_pred))
                fold_metrics["prec"].append(precision_score(y_val, y_pred, zero_division=0))
                fold_metrics["rec"].append(recall_score(y_val, y_pred, zero_division=0))
                fold_metrics["f1"].append(f1_score(y_val, y_pred, zero_division=0))
                fold_metrics["pr_auc"].append(average_precision_score(y_val, y_proba))
                
            results.append({
                "model_name": name,
                "accuracy": np.mean(fold_metrics["acc"]),
                "precision": np.mean(fold_metrics["prec"]),
                "recall": np.mean(fold_metrics["rec"]),
                "f1": np.mean(fold_metrics["f1"]),
                "pr_auc": np.mean(fold_metrics["pr_auc"]),
                "timestamp": datetime.now().isoformat()
            })
            
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(self.output_dir, "experiment_log.csv"), index=False)
        return df

    def generate_plots(self, pipelines, X_train, y_train, X_test, y_test, results_df):
        # Fit all on train
        for name, pipe in pipelines.items():
            pipe.fit(X_train, y_train)
            
        # Top 3 models by PR-AUC
        top3 = results_df.sort_values("pr_auc", ascending=False).head(3)["model_name"].tolist()
        
        # PR Curves
        fig, ax = plt.subplots(figsize=(8, 6))
        for name in top3:
            PrecisionRecallDisplay.from_estimator(pipelines[name], X_test, y_test, ax=ax, name=name)
        plt.title("PR Curves for Top 3 Models")
        plt.savefig(os.path.join(self.output_dir, "pr_curves.png"))
        plt.close(fig)
        
        # Calibration Curves
        fig, ax = plt.subplots(figsize=(8, 6))
        for name in top3:
            CalibrationDisplay.from_estimator(pipelines[name], X_test, y_test, ax=ax, n_bins=10, name=name)
        plt.title("Calibration Curves for Top 3 Models")
        plt.savefig(os.path.join(self.output_dir, "calibration.png"))
        plt.close(fig)
        
        # Best model persistence
        best_name = top3[0]
        dump(pipelines[best_name], os.path.join(self.output_dir, "best_model.joblib"))
        print(f"\nBest model ({best_name}) saved.")

    def run(self):
        print(f"Starting experiment: {self.config.get('experiment_name', 'experiment')}")
        X_train, X_test, y_train, y_test = self.load_data()
        pipelines = self.build_pipelines()
        results_df = self.run_cv(pipelines, X_train, y_train)
        self.generate_plots(pipelines, X_train, y_train, X_test, y_test, results_df)
        print(f"Results saved to {self.output_dir}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python model_selector.py <config.yaml>")
        sys.exit(1)
        
    config_file = sys.argv[1]
    selector = ModelSelector(config_file)
    selector.run()
