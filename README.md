# Assignment 3 — Production-Style ML Service

## Overview

This project converts the supervised Logistic Regression model from Assignment 1 into a reproducible, locally deployable machine learning service.

The project demonstrates:

* Scikit-learn preprocessing pipelines
* Hyperparameter tuning with GridSearchCV
* Model persistence with Joblib
* FastAPI model serving
* Pydantic request validation
* Prediction latency measurement
* Basic API monitoring
* Docker deployment
* Data drift simulation
* Reproducible evaluation

The selected model is **Logistic Regression**, trained on the Telco Customer Churn dataset.

---

# Project Objectives

The final system is designed to:

1. Train a complete Scikit-learn preprocessing + model pipeline.
2. Tune model hyperparameters using cross-validation.
3. Keep the final test set separate from model tuning.
4. Persist the complete inference pipeline.
5. Serve predictions through FastAPI.
6. Validate API requests using Pydantic.
7. Run the API inside Docker.
8. Track basic prediction-service monitoring metrics.
9. Simulate data drift and measure its effect on predictions and performance.
10. Keep the workflow reproducible using fixed random seeds and project-relative paths.

---

# Dataset

The project uses the Telco Customer Churn dataset.

The dataset contains:

* 7,043 records
* 21 original columns
* 19 model features after removing the customer identifier and target
* 1 binary target variable: `Churn`

The target is encoded as:

* `0` = No churn
* `1` = Churn

## Numerical features

* `SeniorCitizen`
* `tenure`
* `MonthlyCharges`
* `TotalCharges`

## Categorical features

* `gender`
* `Partner`
* `Dependents`
* `PhoneService`
* `MultipleLines`
* `InternetService`
* `OnlineSecurity`
* `OnlineBackup`
* `DeviceProtection`
* `TechSupport`
* `StreamingTV`
* `StreamingMovies`
* `Contract`
* `PaperlessBilling`
* `PaymentMethod`

---

# Project Structure

```text
assignment-3-ml-service/
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn copy.csv
│
├── model/
│   ├── model.joblib
│   └── metadata.json
│
├── results/
│   └── drift/
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── drift_simulation.py
├── evaluate.py
├── observations.md
├── README.md
├── requirements.txt
└── train.py
```

---

# Requirements

The project uses:

* Python 3.11
* scikit-learn
* pandas
* NumPy
* Joblib
* FastAPI
* Uvicorn
* Pydantic
* Docker

All application dependencies are pinned in `requirements.txt`.

---

# Local Setup

## 1. Create a virtual environment

From the project root:

```bash
python3 -m venv .venv
```

Activate it:

### macOS / Linux

```bash
source .venv/bin/activate
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

# Train the Model

Run:

```bash
python train.py
```

The training script:

* Loads the dataset
* Removes the customer identifier
* Converts `TotalCharges` to numeric
* Separates features and target
* Creates numerical and categorical preprocessing pipelines
* Combines preprocessing and Logistic Regression into one Pipeline
* Performs GridSearchCV with 5-fold cross-validation
* Tunes `C`, `class_weight`, and `solver`
* Evaluates the selected model on the untouched test set
* Saves the complete Pipeline
* Saves model metadata

The persisted model is saved to:

```text
model/model.joblib
```

Metadata is saved to:

```text
model/metadata.json
```

---

# Evaluate the Persisted Model

Run:

```bash
python evaluate.py
```

The evaluation script loads the persisted Pipeline and evaluates it on the same held-out stratified test split.

It reports:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

Final test results:

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 0.7381 |
| Precision | 0.5043 |
| Recall    | 0.7834 |
| F1 Score  | 0.6136 |
| ROC-AUC   | 0.8413 |

The test set is not used during hyperparameter tuning.

---

# Run the FastAPI Service Locally

Start the API from the project root:

```bash
python -m uvicorn api.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

### Health Check

```text
GET /health
```

Returns the service status and model version.

Example:

```json
{
  "status": "healthy",
  "model_version": "1.0"
}
```

### Prediction

```text
POST /predict
```

Accepts customer information validated using Pydantic and returns:

* prediction
* probability
* model version
* prediction latency

Example response:

```json
{
  "prediction": 1,
  "probability": 0.87,
  "model_version": "1.0",
  "latency_ms": 4.8
}
```

Malformed input is rejected with a clear HTTP `422` validation response.

### Monitoring

```text
GET /metrics
```

Returns:

* total prediction requests
* successful requests
* failed requests
* invalid input requests
* average prediction latency
* prediction-class distribution
* model version

---

# Docker Deployment

Docker is used to package and run the FastAPI service with the persisted model.

## 1. Build the Docker image

From the project root:

```bash
docker build -t assignment-3-ml-service .
```

## 2. Run the container

```bash
docker run --name assignment-3-api -p 8000:8000 assignment-3-ml-service
```

The API will then be available from the host machine at:

```text
http://localhost:8000
```

## 3. Test the container

Health endpoint:

```text
http://localhost:8000/health
```

Interactive documentation:

```text
http://localhost:8000/docs
```

Prediction endpoint:

```text
POST http://localhost:8000/predict
```

Monitoring endpoint:

```text
http://localhost:8000/metrics
```

The API was tested from outside the container, including:

```text
GET /health  → 200 OK
GET /docs    → 200 OK
POST /predict → 200 OK
```

The Docker image contains the application dependencies, FastAPI service, and persisted model pipeline. Development files, virtual environments, datasets, results, and other unnecessary files are excluded using `.dockerignore`.

---

# Data Drift Simulation

Run:

```bash
python drift_simulation.py
```

The drift simulation creates a modified version of the input data with shifted numerical and categorical distributions.

The script compares:

* Numerical feature statistics
* Categorical feature distributions
* Model prediction distributions
* Model performance on the shifted data

Results are saved under:

```text
results/drift/
```

The simulation demonstrated changes in:

* `tenure`
* `MonthlyCharges`
* `TotalCharges`
* `InternetService`
* `Contract`

Prediction distribution and model performance were also compared between the original and shifted data.

Detailed findings are documented in:

```text
observations.md
```

---

# Reproducibility

The project is designed to be reproducible.

Key practices include:

* Random seed `42` is used where randomness is relevant.
* Train/test splitting uses stratification.
* Hyperparameter tuning uses cross-validation.
* The final test set is kept separate from model tuning.
* Preprocessing is stored inside the Scikit-learn Pipeline.
* The complete fitted Pipeline is persisted using Joblib.
* Model metadata is stored separately.
* Project-relative paths are used instead of machine-specific absolute paths.
* Application dependencies are pinned in `requirements.txt`.

---

# Model Persistence

The complete preprocessing + model Pipeline is stored in:

```text
model/model.joblib
```

This means the API does not need to manually recreate preprocessing during inference.

The metadata file:

```text
model/metadata.json
```

contains:

* model version
* algorithm
* training date
* feature names
* numerical features
* categorical features
* target
* best hyperparameters
* cross-validation score
* final test metrics
* package versions

---

# Monitoring

The FastAPI service provides basic monitoring through `/metrics`.

Tracked information includes:

* Total prediction requests
* Successful requests
* Failed requests
* Invalid input requests
* Average prediction latency
* Prediction-class distribution
* Model version

Sensitive customer input values are not unnecessarily logged.

---

# Assignment Findings

The selected Logistic Regression model achieved:

* **Accuracy:** 0.7381
* **Precision:** 0.5043
* **Recall:** 0.7834
* **F1 Score:** 0.6136
* **ROC-AUC:** 0.8413

The model was selected because it provides a reasonable balance of predictive performance, simplicity, interpretability, and deployment efficiency.

The drift simulation demonstrated both input data drift and model-performance degradation. Detailed tuning, deployment, monitoring, and drift findings are documented in `observations.md`.

---

# Documentation

Additional findings and experiment observations are available in:

```text
observations.md
```

This includes:

* Hyperparameter tuning findings
* Successful and unsuccessful experiments
* Model persistence findings
* Local deployment findings
* Docker deployment findings
* Monitoring findings
* Drift simulation findings
* Discussion of performance degradation
* Discussion of when retraining should be considered

---

# Clean Workflow

A complete local workflow can be reproduced using:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python train.py
python evaluate.py
python drift_simulation.py

python -m uvicorn api.main:app --reload
```

For Docker:

```bash
docker build -t assignment-3-ml-service .
docker run --name assignment-3-api -p 8000:8000 assignment-3-ml-service
```

The final system therefore provides a reproducible workflow from model training through evaluation, persistence, API serving, Docker deployment, monitoring, and drift analysis.
