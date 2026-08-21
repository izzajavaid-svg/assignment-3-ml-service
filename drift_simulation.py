import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


# ============================================================
# Configuration
# ============================================================

RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "WA_Fn-UseC_-Telco-Customer-Churn copy.csv"
)

MODEL_PATH = BASE_DIR / "model" / "model.joblib"
METADATA_PATH = BASE_DIR / "model" / "metadata.json"

DRIFT_RESULTS_DIR = BASE_DIR / "results" / "drift"

DRIFT_RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Load data and model
# ============================================================

print("Loading training data...")

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

model_version = metadata["model_version"]


# ============================================================
# Reproduce the same cleaning used during training
# ============================================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce",
)

df = df.drop(
    columns=["customerID", "Churn"]
)

print(f"Original feature shape: {df.shape}")


# ============================================================
# Create shifted dataset
# ============================================================

shifted_df = df.copy()


# ------------------------------------------------------------
# Numerical feature shifts
# ------------------------------------------------------------

# Increase monthly charges by approximately 30%
shifted_df["MonthlyCharges"] = (
    shifted_df["MonthlyCharges"] * 1.30
)


# Increase tenure for a different customer population
shifted_df["tenure"] = (
    shifted_df["tenure"] * 0.70
).round().astype(int)


# Increase total charges consistently
shifted_df["TotalCharges"] = (
    shifted_df["TotalCharges"] * 1.25
)


# ------------------------------------------------------------
# Categorical feature shifts
# ------------------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

# Shift contract distribution toward month-to-month
contract_values = shifted_df["Contract"].dropna().unique()

shifted_df["Contract"] = rng.choice(
    contract_values,
    size=len(shifted_df),
    p=[
        0.65 if value == "Month-to-month" else
        0.35 / (len(contract_values) - 1)
        for value in contract_values
    ],
)


# Shift internet-service distribution
internet_values = shifted_df["InternetService"].dropna().unique()

shifted_df["InternetService"] = rng.choice(
    internet_values,
    size=len(shifted_df),
    p=[
        0.60 if value == "Fiber optic" else
        0.40 / (len(internet_values) - 1)
        for value in internet_values
    ],
)


# ============================================================
# Numerical distribution comparison
# ============================================================

numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

numerical_comparison = []

for feature in numerical_features:

    training_mean = df[feature].mean()
    shifted_mean = shifted_df[feature].mean()

    training_median = df[feature].median()
    shifted_median = shifted_df[feature].median()

    numerical_comparison.append(
        {
            "feature": feature,
            "training_mean": training_mean,
            "shifted_mean": shifted_mean,
            "mean_difference": shifted_mean - training_mean,
            "training_median": training_median,
            "shifted_median": shifted_median,
            "median_difference": shifted_median - training_median,
        }
    )


numerical_comparison_df = pd.DataFrame(
    numerical_comparison
)


# ============================================================
# Categorical distribution comparison
# ============================================================

categorical_features = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

categorical_comparison = []

for feature in categorical_features:

    training_distribution = (
        df[feature]
        .value_counts(normalize=True)
    )

    shifted_distribution = (
        shifted_df[feature]
        .value_counts(normalize=True)
    )

    categories = sorted(
        set(training_distribution.index)
        | set(shifted_distribution.index)
    )

    for category in categories:

        training_probability = (
            training_distribution.get(category, 0)
        )

        shifted_probability = (
            shifted_distribution.get(category, 0)
        )

        categorical_comparison.append(
            {
                "feature": feature,
                "category": category,
                "training_proportion": training_probability,
                "shifted_proportion": shifted_probability,
                "proportion_difference": (
                    shifted_probability
                    - training_probability
                ),
            }
        )


categorical_comparison_df = pd.DataFrame(
    categorical_comparison
)


# ============================================================
# Model predictions
# ============================================================

print("\nGenerating predictions...")

training_predictions = model.predict(df)

shifted_predictions = model.predict(shifted_df)


# ============================================================
# Prediction distribution comparison
# ============================================================

training_prediction_distribution = (
    pd.Series(training_predictions)
    .value_counts(normalize=True)
    .sort_index()
)

shifted_prediction_distribution = (
    pd.Series(shifted_predictions)
    .value_counts(normalize=True)
    .sort_index()
)

prediction_classes = sorted(
    set(training_prediction_distribution.index)
    | set(shifted_prediction_distribution.index)
)

prediction_comparison = []

for prediction_class in prediction_classes:

    training_probability = (
        training_prediction_distribution
        .get(prediction_class, 0)
    )

    shifted_probability = (
        shifted_prediction_distribution
        .get(prediction_class, 0)
    )

    prediction_comparison.append(
        {
            "prediction_class": int(prediction_class),
            "training_proportion": training_probability,
            "shifted_proportion": shifted_probability,
            "proportion_difference": (
                shifted_probability
                - training_probability
            ),
        }
    )


prediction_comparison_df = pd.DataFrame(
    prediction_comparison
)


# ============================================================
# Performance comparison
# ============================================================

# Reload target because it was removed from the feature data
original_df = pd.read_csv(DATA_PATH)

y = original_df["Churn"].map(
    {
        "Yes": 1,
        "No": 0,
    }
)

shifted_predictions = model.predict(shifted_df)

shifted_probabilities = None

if hasattr(model, "predict_proba"):
    shifted_probabilities = model.predict_proba(
        shifted_df
    )[:, 1]


shifted_accuracy = accuracy_score(
    y,
    shifted_predictions,
)

shifted_f1 = f1_score(
    y,
    shifted_predictions,
)

shifted_roc_auc = None

if shifted_probabilities is not None:
    shifted_roc_auc = roc_auc_score(
        y,
        shifted_probabilities,
    )


# ============================================================
# Save results
# ============================================================

numerical_comparison_df.to_csv(
    DRIFT_RESULTS_DIR / "numerical_comparison.csv",
    index=False,
)

categorical_comparison_df.to_csv(
    DRIFT_RESULTS_DIR / "categorical_comparison.csv",
    index=False,
)

prediction_comparison_df.to_csv(
    DRIFT_RESULTS_DIR / "prediction_comparison.csv",
    index=False,
)


performance_results = {
    "model_version": model_version,
    "shifted_accuracy": shifted_accuracy,
    "shifted_f1": shifted_f1,
    "shifted_roc_auc": shifted_roc_auc,
}

with open(
    DRIFT_RESULTS_DIR / "performance_results.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        performance_results,
        file,
        indent=4,
    )


# ============================================================
# Display results
# ============================================================

print("\n" + "=" * 60)
print("DRIFT SIMULATION RESULTS")
print("=" * 60)

print("\nNumerical feature comparison:")
print(
    numerical_comparison_df.to_string(
        index=False
    )
)

print("\nCategorical feature comparison:")
print(
    categorical_comparison_df.to_string(
        index=False
    )
)

print("\nPrediction distribution:")
print(
    prediction_comparison_df.to_string(
        index=False
    )
)

print("\nShifted dataset performance:")

print(
    f"Accuracy:  {shifted_accuracy:.4f}"
)

print(
    f"F1 Score:  {shifted_f1:.4f}"
)

if shifted_roc_auc is not None:
    print(
        f"ROC-AUC:   {shifted_roc_auc:.4f}"
    )

print(
    f"\nDrift results saved to: {DRIFT_RESULTS_DIR}"
)