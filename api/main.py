"""API de estimativa de risco SLO para o SRE Monitoring."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "mlops" / "src"))
from slo_features import FEATURES as SLO_FEATURES, features_from_metrics  # noqa: E402

SLO_MODEL_PATH = BASE_DIR / "mlops" / "models" / "slo_risk_model.pkl"
SLO_INFO_PATH = BASE_DIR / "mlops" / "models" / "slo_model_info.json"

slo_model = joblib.load(SLO_MODEL_PATH) if SLO_MODEL_PATH.exists() else None
slo_model_info = json.loads(SLO_INFO_PATH.read_text()) if SLO_INFO_PATH.exists() else {}
HORIZON_MINUTES = int(slo_model_info.get("horizon_minutes", 60))
DEMO_SERVICE_NAME = "astroshop-cart"

app = FastAPI(title="SRE Monitoring API")

AI_SLO_RISK = Gauge(
    "ai_slo_risk_score_percent",
    "Score proxy nao calibrado de risco SLO para os proximos 60 minutos",
    ["service", "data_source"],
)
AI_SLO_MODEL_LOADED = Gauge("ai_slo_model_loaded", "1 se o modelo SLO estiver carregado")
AI_SLO_PREDICTION_AVAILABLE = Gauge(
    "ai_slo_prediction_available", "1 quando existe um score SLO publicado"
)
AI_SLO_MODEL_LOADED.set(1 if slo_model is not None else 0)
AI_SLO_PREDICTION_AVAILABLE.set(0)
DEMO_DATA_ACTIVE = False


class SLOObservation(BaseModel):
    service_name: str = Field(default=DEMO_SERVICE_NAME, min_length=1, max_length=128)
    cpu_usage_m: float = Field(ge=0)
    cpu_requests_m: float = Field(gt=0)
    cpu_throttled_mcores: float = Field(ge=0)
    mem_usage_bytes: float = Field(ge=0)
    mem_limits_bytes: float = Field(gt=0)
    total_requests_5m: float = Field(gt=0)
    failures: float = Field(ge=0)
    rt_p95_us: float = Field(ge=0)
    rt_p99_us: float = Field(ge=0)


def predict_slo_risk(observation: SLOObservation):
    if slo_model is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo SLO indisponivel. Execute o treino antes de usar este endpoint.",
        )
    metrics = observation.model_dump()
    if metrics["failures"] > metrics["total_requests_5m"]:
        raise HTTPException(
            status_code=422,
            detail="Falhas nao podem exceder o volume de requisicoes.",
        )
    features = features_from_metrics(metrics)
    frame = pd.DataFrame([features])[SLO_FEATURES]
    positive_index = list(slo_model.classes_).index(1)
    probability = float(slo_model.predict_proba(frame)[0][positive_index])
    return probability, features


@app.get("/")
def home():
    return {"message": "SRE Monitoring API is running"}


@app.get("/health")
def health():
    model_loaded = slo_model is not None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "slo_model_loaded": model_loaded,
        "slo_model": slo_model_info,
    }


@app.post("/predict-slo")
def predict_slo(observation: SLOObservation):
    global DEMO_DATA_ACTIVE
    probability, features = predict_slo_risk(observation)
    score_percent = round(probability * 100, 2)
    if DEMO_DATA_ACTIVE and observation.service_name == DEMO_SERVICE_NAME:
        AI_SLO_RISK.remove(DEMO_SERVICE_NAME, "demo_synthetic")
        DEMO_DATA_ACTIVE = False
    AI_SLO_RISK.labels(
        service=observation.service_name,
        data_source="api_input",
    ).set(score_percent)
    AI_SLO_PREDICTION_AVAILABLE.set(1)
    return {
        "service_name": observation.service_name,
        "risk_score": round(probability, 4),
        "risk_score_percent": score_percent,
        "horizon_minutes": HORIZON_MINUTES,
        "slo_target": ">=99% requisicoes bem-sucedidas em uma janela de 30 minutos",
        "data_source": "api_input",
        "label_source": (
            "Falhas >1% medidas na janela futura de 60 minutos ou eventos "
            "AVAILABILITY/ERROR relacionados ao servico; o treino inclui exemplos "
            "sinteticos e nao confirma uma violacao SLO"
        ),
        "probability_calibrated": False,
        "observed_failure_rate_5m_percent": round(features["failure_rate_pct"], 4),
        "model": slo_model_info.get("model", "RandomForestClassifier"),
    }


@app.get("/metrics")
def prometheus_metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def publish_demo_prediction():
    global DEMO_DATA_ACTIVE
    if slo_model is None:
        return

    observation = SLOObservation(
        service_name=DEMO_SERVICE_NAME,
        cpu_usage_m=41.5,
        cpu_requests_m=150.0,
        cpu_throttled_mcores=28.0,
        mem_usage_bytes=1_637_456_281.6,
        mem_limits_bytes=2_684_354_560.0,
        total_requests_5m=1000.0,
        failures=10.0,
        rt_p95_us=32_500.0,
        rt_p99_us=438_500.0,
    )
    probability, _ = predict_slo_risk(observation)
    AI_SLO_RISK.labels(
        service=DEMO_SERVICE_NAME,
        data_source="demo_synthetic",
    ).set(round(probability * 100, 2))
    AI_SLO_PREDICTION_AVAILABLE.set(1)
    DEMO_DATA_ACTIVE = True


publish_demo_prediction()
