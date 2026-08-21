# Assignment 3 — Observations and Findings

## 1. Tuning Findings

Logistic Regression from Assignment 1 was selected for the production-style ML service.

A complete Scikit-learn Pipeline was created containing:

* Numerical preprocessing
* Categorical preprocessing
* Logistic Regression

Numerical features were median-imputed and standardized. Categorical features were imputed using the most frequent value and one-hot encoded. All preprocessing is contained inside the Pipeline so that the same transformations are automatically applied during training and inference.

### Hyperparameter tuning

GridSearchCV with 5-fold cross-validation was used to tune Logistic Regression.

The following three hyperparameters were tuned:

* `C`
* `class_weight`
* `solver`

The best configuration was:

```text
C = 1
class_weight = balanced
solver = lbfgs
```

The best cross-validation F1 score was:

```text
0.6332
```

The test set was kept separate from GridSearchCV and was not used during model selection.

### Final test results

After selecting the best configuration, the final model was evaluated once on the untouched test set.

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 0.7381 |
| Precision | 0.5043 |
| Recall    | 0.7834 |
| F1 Score  | 0.6136 |
| ROC-AUC   | 0.8413 |

### Finding

The model achieved good ROC-AUC and relatively high recall. The high recall is useful for customer churn prediction because identifying customers who are likely to churn can be important for retention actions.

The test F1 score was lower than the cross-validation F1 score, showing that cross-validation performance was somewhat higher than performance on the final unseen test set.

The selected model was kept as the production model because it provided a reasonable balance of performance, simplicity, interpretability, and deployment efficiency.

---

## 2. Successful and Unsuccessful Experiments

### Successful experiments

The following components were successfully implemented and tested:

* Scikit-learn preprocessing Pipeline
* GridSearchCV hyperparameter tuning
* Final test evaluation
* Pipeline persistence using Joblib
* FastAPI model serving
* Pydantic request validation
* Prediction probability output
* Prediction latency measurement
* Monitoring metrics
* Docker image creation
* Docker container execution
* API testing from outside the Docker container
* Drift simulation

The persisted artifact was successfully loaded again and verified as a Scikit-learn `Pipeline`.

### Unsuccessful experiment — Docker Desktop

Docker Desktop could not be installed on the available macOS environment because the machine was running macOS 13.7.8 while the relevant Docker Desktop release required macOS 14.

Instead of changing the operating system solely for this assignment, Colima was used as an alternative Docker runtime.

This approach successfully provided the Docker CLI and Docker daemon required for the assignment.

The Docker image was subsequently built and the API successfully ran inside a container.

### Finding

The failed Docker Desktop installation did not prevent completion of the Docker requirement. Using Colima provided the required local Docker environment while keeping the existing macOS installation unchanged.

---

## 3. Model Persistence Findings

The complete preprocessing and model Pipeline was saved as:

```text
model/model.joblib
```

The Pipeline contains both preprocessing and Logistic Regression.

The model was loaded again after saving and successfully produced a prediction.

The verification output confirmed:

```text
Loaded model type: Pipeline
Sample prediction: 0
```

Model metadata was stored separately in:

```text
model/metadata.json
```

The metadata records:

* Model version
* Algorithm
* Training date
* Feature names
* Numerical features
* Categorical features
* Target
* Best hyperparameters
* Cross-validation score
* Final test metrics
* Package versions

### Finding

Persisting the complete Pipeline prevents the API from having to manually reproduce preprocessing. This makes training and inference more reproducible and reduces the risk of training-serving inconsistencies.

---

## 4. Deployment Findings

The model was exposed through FastAPI using:

```text
GET /health
POST /predict
GET /metrics
```

The model is loaded once during application startup rather than being loaded for every prediction request.

The FastAPI service successfully returned:

* Model predictions
* Prediction probability
* Model version
* Prediction latency

Malformed prediction requests were rejected with HTTP 422 validation errors.

### Local deployment

The API successfully started locally using Uvicorn.

The application reported:

```text
Model loaded successfully. Version: 1.0
Application startup complete.
```

### Docker deployment

The Docker image was successfully built:

```text
assignment-3-ml-service:latest
```

The container successfully started and exposed port 8000.

The Dockerized application reported:

```text
Application startup complete.
Model loaded successfully. Version: 1.0
Uvicorn running on http://0.0.0.0:8000
```

The following endpoints were tested successfully from outside the container:

```text
GET /health       → 200 OK
GET /docs         → 200 OK
POST /predict     → 200 OK
```

### Finding

The same persisted ML Pipeline successfully worked in both the local Python environment and the Docker container. This demonstrates that the service is locally deployable and reproducible rather than depending on manual preprocessing or machine-specific runtime configuration.

---

## 5. Monitoring Findings

The API tracks the following monitoring information:

* Total prediction requests
* Successful prediction requests
* Failed prediction requests
* Invalid input requests
* Average prediction latency
* Prediction-class distribution
* Model version

An observed monitoring result was:

```json
{
    "model_version": "1.0",
    "total_requests": 2,
    "successful_requests": 2,
    "failed_requests": 0,
    "invalid_input_requests": 2,
    "average_prediction_latency_ms": 40.44,
    "prediction_class_distribution": {
        "0": 0,
        "1": 2
    }
}
```

The API also logs the model version, prediction class, and prediction latency for successful predictions.

Sensitive customer input values are not unnecessarily written to the logs.

### Finding

The monitoring implementation provides basic visibility into both service operation and model behavior.

For example, an API can remain available and return successful responses while the distribution of predictions changes. Monitoring prediction distribution and latency therefore provides information that cannot be obtained from API availability alone.

---

## 6. Drift Simulation Findings

A modified dataset was created to simulate a change in the distribution of incoming data.

The original training data contained:

```text
7043 rows
19 model features
```

Important numerical features were shifted to create a different input distribution.

### Numerical distribution comparison

| Feature        | Training Mean | Shifted Mean | Difference |
| -------------- | ------------: | -----------: | ---------: |
| SeniorCitizen  |        0.1621 |       0.1621 |     0.0000 |
| tenure         |       32.3711 |      22.6577 |    -9.7135 |
| MonthlyCharges |       64.7617 |      84.1902 |   +19.4285 |
| TotalCharges   |     2283.3004 |    2854.1256 |  +570.8251 |

The largest changes were observed in `tenure`, `MonthlyCharges`, and `TotalCharges`.

### Categorical distribution comparison

Categorical distributions were also compared.

For example:

| Feature         | Category       | Training Proportion | Shifted Proportion |
| --------------- | -------------- | ------------------: | -----------------: |
| InternetService | DSL            |              34.37% |             19.74% |
| InternetService | Fiber optic    |              43.96% |             60.93% |
| Contract        | Month-to-month |              55.02% |             65.78% |

These changes demonstrate that the simulated drift affected both numerical and categorical inputs.

### Prediction distribution

The model prediction distribution changed from:

| Class | Original | Shifted |
| ----- | -------: | ------: |
| 0     |   59.01% |  53.71% |
| 1     |   40.99% |  46.29% |

The proportion of positive churn predictions increased by approximately 5.30 percentage points.

### Performance under drift

Because ground-truth labels were available for the shifted dataset, model performance was also evaluated.

| Metric   | Original Test | Shifted Data |
| -------- | ------------: | -----------: |
| Accuracy |        0.7381 |       0.6210 |
| F1 Score |        0.6136 |       0.4796 |
| ROC-AUC  |        0.8413 |       0.6889 |

Performance decreased across all three metrics.

### Finding

The drift simulation demonstrates both:

**Data drift:** the distributions of important numerical and categorical features changed.

**Model-performance degradation:** the model's accuracy, F1 score, and ROC-AUC decreased on the shifted data.

The results show that a production ML system should monitor both the input data distribution and model performance when ground-truth labels become available.

---

## 7. Drift Does Not Automatically Mean Retraining

Detecting drift does not automatically mean that the model should be retrained.

Before retraining, the change should be investigated to determine:

* Whether the drift is persistent
* Whether the change represents a genuine production population shift
* Whether the performance degradation is significant
* Whether sufficient new labeled data is available
* Whether retraining would actually improve performance

Retraining should therefore be treated as a decision based on evidence rather than an automatic response to every detected distribution change.

---

## 8. Overall Conclusion

The Assignment 3 objective was achieved by converting the Assignment 1 Logistic Regression model into a reproducible local ML service.

The completed workflow is:

```text
Training Data
     ↓
Scikit-learn Pipeline
     ↓
GridSearchCV
     ↓
Final Test Evaluation
     ↓
Persisted Pipeline
     ↓
FastAPI
     ↓
Docker
     ↓
Monitoring
     ↓
Drift Simulation
```

The final model achieved an ROC-AUC of **0.8413** and recall of **0.7834** on the untouched test set.

The API successfully served predictions locally and from inside Docker.

The drift experiment demonstrated that changes in the input distribution can alter prediction distributions and lead to measurable performance degradation.

The project therefore demonstrates the complete workflow required for a basic production-style machine learning service: reproducible training, preprocessing, tuning, persistence, serving, containerization, monitoring, and drift analysis.
