import os
import json
import urllib.request
import urllib.parse
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from prometheus_client import Gauge, generate_latest, CONTENT_TYPE_LATEST

app = FastAPI(title="AI Cloud Monitoring API")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "mlops" / "models" / "cpu_model.pkl"

PROMETHEUS_URL = os.getenv(
    "PROMETHEUS_URL",
    "http://host.docker.internal:9090/api/v1/query"
)

model = joblib.load(MODEL_PATH)

# Prometheus metrics
AI_PREDICTED_CPU = Gauge(
    "ai_predicted_cpu_usage_percent",
    "Predicted CPU usage for the next 5 minutes"
)

AI_CURRENT_CPU = Gauge(
    "ai_current_cpu_usage_percent",
    "Current CPU usage"
)


class Metrics(BaseModel):
    cpu_usage_percent: float = Field(ge=0, le=100)
    ram_usage_percent: float = Field(ge=0, le=100)
    cpu_previous: float = Field(ge=0, le=100)
    ram_previous: float = Field(ge=0, le=100)


def predict_cpu(cpu, ram, cpu_previous, ram_previous):
    features = pd.DataFrame([{
        "cpu_usage_percent": cpu,
        "ram_usage_percent": ram,
        "cpu_previous": cpu_previous,
        "ram_previous": ram_previous
    }])

    return float(model.predict(features)[0])


def get_prometheus_value(query):
    params = urllib.parse.urlencode({"query": query})
    url = f"{PROMETHEUS_URL}?{params}"

    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode())

        results = data["data"]["result"]

        if not results:
            raise ValueError("No metric returned")

        return float(results[0]["value"][1])

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Prometheus query failed: {error}"
        )


@app.get("/")
def home():
    return {
        "message": "AI Cloud Monitoring API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
def predict(metrics: Metrics):
    prediction = predict_cpu(
        metrics.cpu_usage_percent,
        metrics.ram_usage_percent,
        metrics.cpu_previous,
        metrics.ram_previous
    )

    return {
        "predicted_cpu_usage_percent": round(prediction, 2),
        "prediction_horizon": "5 minutes"
    }


@app.get("/predict-live")
def predict_live():
    cpu_query = (
        '100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])))'
    )

    ram_query = (
        '100 * (1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)'
    )

    cpu_previous_query = (
        '100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m] offset 15s)))'
    )

    ram_previous_query = (
        '100 * (1 - (node_memory_MemAvailable_bytes offset 15s / node_memory_MemTotal_bytes offset 15s))'
    )

    cpu = get_prometheus_value(cpu_query)
    ram = get_prometheus_value(ram_query)

    cpu_previous = get_prometheus_value(cpu_previous_query)
    ram_previous = get_prometheus_value(ram_previous_query)

    prediction = predict_cpu(
        cpu,
        ram,
        cpu_previous,
        ram_previous
    )

    return {
        "current_cpu_percent": round(cpu, 2),
        "current_ram_percent": round(ram, 2),
        "previous_cpu_percent": round(cpu_previous, 2),
        "previous_ram_percent": round(ram_previous, 2),
        "predicted_cpu_usage_percent": round(prediction, 2),
        "prediction_horizon": "5 minutes"
    }


@app.get("/metrics")
def prometheus_metrics():
    result = predict_live()

    AI_PREDICTED_CPU.set(
        result["predicted_cpu_usage_percent"]
    )

    AI_CURRENT_CPU.set(
        result["current_cpu_percent"]
    )

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
