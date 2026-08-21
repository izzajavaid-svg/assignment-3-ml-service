import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import PredictionRequest, PredictionResponse


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model" / "model.joblib"
METADATA_PATH = BASE_DIR / "model" / "metadata.json"


# ============================================================
# Application state
# ============================================================

model = None
model_version = None


# ============================================================
# Monitoring counters
# ============================================================

total_requests = 0
successful_requests = 0
failed_requests = 0
invalid_input_requests = 0

total_prediction_latency_ms = 0.0
prediction_class_counts = {
    0: 0,
    1: 0,
}


# ============================================================
# Application startup
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    global model_version

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    model_version = metadata["model_version"]

    print(f"Model loaded successfully. Version: {model_version}")

    yield

    print("API shutting down.")


# ============================================================
# FastAPI application
# ============================================================

app = FastAPI(
    title="Customer Churn ML Service",
    version="1.0",
    lifespan=lifespan,
)

# ============================================================
# Validation error monitoring
# ============================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    global invalid_input_requests

    invalid_input_requests += 1

    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid input",
            "details": exc.errors(),
        },
    )


# ============================================================
# Health endpoint
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_version": model_version,
    }


# ============================================================
# Prediction endpoint
# ============================================================

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    global total_requests
    global successful_requests
    global failed_requests
    global total_prediction_latency_ms

    total_requests += 1

    start_time = time.perf_counter()

    try:
        input_data = pd.DataFrame([request.model_dump()])

        prediction = int(model.predict(input_data)[0])

        probability = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            probability = float(probabilities[1])

        latency_ms = (time.perf_counter() - start_time) * 1000

        successful_requests += 1
        total_prediction_latency_ms += latency_ms
        prediction_class_counts[prediction] += 1
        print(
            f"Prediction completed | "
            f"model_version={model_version} | "
            f"prediction={prediction} | "
            f"latency_ms={latency_ms:.3f}"
            )
        

        return PredictionResponse(
            prediction=prediction,
            probability=probability,
            model_version=model_version,
            latency_ms=round(latency_ms, 3),
        )

    except Exception:
        failed_requests += 1
        raise


# ============================================================
# Monitoring endpoint
# ============================================================

@app.get("/metrics")
def metrics():
    average_latency = (
        total_prediction_latency_ms / successful_requests
        if successful_requests > 0
        else 0.0
    )

    return {
        "model_version": model_version,
        "total_requests": total_requests,
        "successful_requests": successful_requests,
        "failed_requests": failed_requests,
        "invalid_input_requests": invalid_input_requests,
        "average_prediction_latency_ms": round(average_latency, 3),
        "prediction_class_distribution": prediction_class_counts,
    }
    