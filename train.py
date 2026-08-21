from pathlib import Path
import json
import platform
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


# ============================================================
# 1. Reproducibility and project paths
# ============================================================

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "WA_Fn-UseC_-Telco-Customer-Churn copy.csv"
)

MODEL_DIR = PROJECT_ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"


# ============================================================
# 2. Load dataset
# ============================================================

df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape}")


# ============================================================
# 3. Basic cleaning
# ============================================================

# Customer ID is an identifier and should not be used as a feature.
df = df.drop(columns=["customerID"])

# TotalCharges is stored as text in the original dataset.
# Convert it to numeric; invalid/blank values become NaN.
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)


# ============================================================
# 4. Separate features and target
# ============================================================

X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# ============================================================
# 5. Define feature groups
# ============================================================

NUMERICAL_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    column
    for column in X.columns
    if column not in NUMERICAL_FEATURES
]


# ============================================================
# 6. Train-test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=y,
)


# ============================================================
# 7. Preprocessing pipelines
# ============================================================

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            NUMERICAL_FEATURES,
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES,
        ),
    ]
)


# ============================================================
# 8. Complete ML Pipeline
# ============================================================

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_SEED,
            ),
        ),
    ]
)


# ============================================================
# 9. Hyperparameter tuning
# ============================================================

param_grid = [
    {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__solver": ["lbfgs"],
        "model__class_weight": [None, "balanced"],
    },
    {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__solver": ["liblinear"],
        "model__class_weight": [None, "balanced"],
    },
]

grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,
    return_train_score=True,
)

print("\nStarting GridSearchCV...")

grid_search.fit(X_train, y_train)

print("\nGridSearchCV completed.")

print("\nBest parameters:")
print(grid_search.best_params_)

print("\nBest cross-validation F1 score:")
print(grid_search.best_score_)


# ============================================================
# 10. Final test evaluation
# ============================================================

best_model = grid_search.best_estimator_

test_predictions = best_model.predict(X_test)

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions
)

test_recall = recall_score(
    y_test,
    test_predictions
)

test_f1 = f1_score(
    y_test,
    test_predictions
)

test_roc_auc = roc_auc_score(
    y_test,
    test_probabilities
)

print("\nFinal test evaluation:")
print(f"Accuracy:  {test_accuracy:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall:    {test_recall:.4f}")
print(f"F1 Score:  {test_f1:.4f}")
print(f"ROC-AUC:   {test_roc_auc:.4f}")


# ============================================================
# 11. Save model and metadata
# ============================================================

joblib.dump(
    best_model,
    MODEL_PATH
)

print(f"\nSaved model pipeline to: {MODEL_PATH}")


metadata = {
    "model_version": "1.0",
    "algorithm": "LogisticRegression",
    "training_date": datetime.now(timezone.utc).isoformat(),
    "feature_names": X.columns.tolist(),
    "numerical_features": NUMERICAL_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "target": "Churn",
    "best_parameters": grid_search.best_params_,
    "cross_validation_f1": float(grid_search.best_score_),
    "test_metrics": {
        "accuracy": float(test_accuracy),
        "precision": float(test_precision),
        "recall": float(test_recall),
        "f1": float(test_f1),
        "roc_auc": float(test_roc_auc),
    },
    "package_versions": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    },
}


with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        metadata,
        file,
        indent=4
    )


print(f"Saved metadata to: {METADATA_PATH}")


# ============================================================
# 12. Verify persisted pipeline
# ============================================================

loaded_model = joblib.load(MODEL_PATH)

loaded_prediction = loaded_model.predict(
    X_test.head(1)
)

print("\nPersisted pipeline verification:")
print(
    f"Loaded model type: "
    f"{type(loaded_model).__name__}"
)

print(
    f"Sample prediction: "
    f"{int(loaded_prediction[0])}"
)

print("\nTraining completed successfully.")