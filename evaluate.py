from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


# ============================================================
# Configuration
# ============================================================

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn copy.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "model.joblib"
METADATA_PATH = PROJECT_ROOT / "model" / "metadata.json"


# ============================================================
# Load data
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

# Convert TotalCharges to numeric.
# Invalid values are converted to NaN and handled by the
# pipeline's numerical imputer.
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce",
)

# Remove identifier column because it is not a model feature.
df = df.drop(columns=["customerID"])

# Convert target to binary.
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1,
})

X = df.drop(columns=["Churn"])
y = df["Churn"]


# ============================================================
# Recreate the original train/test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=y,
)


# ============================================================
# Load persisted pipeline
# ============================================================

print("Loading persisted model pipeline...")

model = joblib.load(MODEL_PATH)

print(f"Loaded model from: {MODEL_PATH}")


# ============================================================
# Evaluate untouched test set
# ============================================================

print("\nEvaluating on the held-out test set...")

test_predictions = model.predict(X_test)
test_probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, test_probabilities)


# ============================================================
# Display results
# ============================================================

print("\n" + "=" * 60)
print("FINAL TEST EVALUATION")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")


# ============================================================
# Compare against saved metadata
# ============================================================

if METADATA_PATH.exists():

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    print("\nSaved metadata found.")
    print(f"Model version: {metadata.get('model_version', 'unknown')}")

print("\nEvaluation completed successfully.")