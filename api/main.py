"""API de prediction du CPU a 5 minutes (AI Cloud Monitoring).

Les features sont calculees par mlops/src/features.py, le meme fichier
que celui de l'entrainement : l'API et le modele voient la meme chose.
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "mlops" / "src"))
from features import CPU_QUERY, CPU_QUERY_OFFSET, FEATURES, live_features  # noqa: E402

MODEL_PATH = BASE_DIR / "mlops" / "models" / "cpu_model.pkl"
INFO_PATH = BASE_DIR / "mlops" / "models" / "model_info.json"
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://127.0.0.1:9090/api/v1/query")

model = joblib.load(MODEL_PATH)
model_info = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {"version": "inconnue", "run_id": "inconnu"}

app = FastAPI(title="AI Cloud Monitoring API")

# Metriques publiees pour Prometheus / Grafana
AI_PREDICTED_CPU = Gauge("ai_predicted_cpu_usage_percent", "CPU moyen predit pour les 5 prochaines minutes (%)")
AI_CURRENT_CPU = Gauge("ai_current_cpu_usage_percent", "CPU moyen des 5 dernieres minutes (%)")
AI_CPU_CHANGE_1M = Gauge("ai_cpu_change_1m", "Variation du CPU sur 1 minute (points de %)")
AI_CPU_CHANGE_5M = Gauge("ai_cpu_change_5m", "Variation du CPU sur 5 minutes (points de %)")
AI_PROMETHEUS_UP = Gauge("ai_prometheus_reachable", "1 si l'API arrive a lire Prometheus, sinon 0")
AI_MODEL_INFO = Gauge("ai_model_info", "Version du modele en service (valeur toujours 1)", ["version", "run_id"])
AI_MODEL_INFO.labels(version=str(model_info.get("version")), run_id=str(model_info.get("run_id"))).set(1)


class Features(BaseModel):
    cpu_usage_percent: float = Field(ge=0, le=100)
    cpu_change_1m: float = Field(ge=-100, le=100)
    cpu_change_5m: float = Field(ge=-100, le=100)


def predict_cpu(features):
    frame = pd.DataFrame([features])[FEATURES]
    return min(100.0, max(0.0, float(model.predict(frame)[0])))


def prometheus_value(query):
    url = f"{PROMETHEUS_URL}?{urllib.parse.urlencode({'query': query})}"
    with urllib.request.urlopen(url, timeout=5) as response:
        results = json.loads(response.read().decode())["data"]["result"]
    if not results:
        raise ValueError(f"aucune valeur pour : {query}")
    return float(results[0]["value"][1])


def read_live_features():
    return live_features(
        prometheus_value(CPU_QUERY),
        prometheus_value(CPU_QUERY_OFFSET.format(offset="1m")),
        prometheus_value(CPU_QUERY_OFFSET.format(offset="5m")),
    )


@app.get("/")
def home():
    return {"message": "AI Cloud Monitoring API is running", "model_version": model_info.get("version")}


@app.get("/health")
def health():
    try:
        prometheus_value(CPU_QUERY)
        prometheus_ok = True
    except Exception:
        prometheus_ok = False
    return {
        "status": "healthy" if prometheus_ok else "degraded",
        "model_loaded": model is not None,
        "model_version": model_info.get("version"),
        "prometheus_reachable": prometheus_ok,
    }


@app.post("/predict")
def predict(features: Features):
    return {
        "predicted_cpu_usage_percent": round(predict_cpu(features.model_dump()), 2),
        "prediction_horizon": "5 minutes",
        "model_version": model_info.get("version"),
    }


@app.get("/predict-live")
def predict_live():
    try:
        features = read_live_features()
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Lecture Prometheus impossible : {error}")
    return {
        **{name: round(value, 2) for name, value in features.items()},
        "predicted_cpu_usage_percent": round(predict_cpu(features), 2),
        "prediction_horizon": "5 minutes",
        "model_version": model_info.get("version"),
    }


@app.get("/metrics")
def prometheus_metrics():
    # Toujours 200 : si Prometheus est momentanement indisponible, on le signale
    # par ai_prometheus_reachable = 0 au lieu de faire tomber la cible.
    try:
        features = read_live_features()
        AI_CURRENT_CPU.set(features["cpu_usage_percent"])
        AI_CPU_CHANGE_1M.set(features["cpu_change_1m"])
        AI_CPU_CHANGE_5M.set(features["cpu_change_5m"])
        AI_PREDICTED_CPU.set(predict_cpu(features))
        AI_PROMETHEUS_UP.set(1)
    except Exception:
        AI_PROMETHEUS_UP.set(0)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
