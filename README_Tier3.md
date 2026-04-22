# Tier 3: Model Selection Framework

## Overview
The `ModelSelector` class (`model_selector.py`) provides a declarative configuration-driven framework to run machine learning pipelines. It accepts a JSON or YAML configuration file, dynamically constructs preprocessing and modeling pipelines, performs cross-validation, and outputs experiment results to a timestamped directory.

## Adding a New Model Family
To add a new model family, follow these steps:
1. **Import the model**: Open `model_selector.py` and import the new model class from `scikit-learn` or another compatible library (e.g., XGBoost, LightGBM).
2. **Register the model**: Add an entry to the `MODEL_REGISTRY` dictionary mapping a string name to the class. For example:
   ```python
   from sklearn.svm import SVC
   MODEL_REGISTRY["SVC"] = SVC
   ```
3. **Configure the pipeline**: In your YAML configuration file, define a model item with `type: "SVC"`, and provide any constructor arguments under `params`. Also, set `requires_scaling: true` if the model is sensitive to feature scaling.

## Running the Framework
Run the base reproduction config:
```bash
python model_selector.py base_config.yaml
```

Run the GradientBoostingClassifier config:
```bash
python model_selector.py gbc_config.yaml
```

Outputs will be saved in `results_tier3/`.
