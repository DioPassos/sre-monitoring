import json
from pathlib import Path


DS = {"type": "prometheus", "uid": "cg66h733crp4wd"}
REDUCE_LAST = {"calcs": ["lastNotNull"], "fields": "", "values": False}
LEGEND = {
    "legend": {"displayMode": "list", "placement": "bottom"},
    "tooltip": {"mode": "multi"},
}


def target(expr, ref="A", **query_options):
    return {"refId": ref, "datasource": DS, "expr": expr, **query_options}


def position(x, y, width, height):
    return {"x": x, "y": y, "w": width, "h": height}


def status_panel(panel_id, title, x, y, width, metric):
    return {
        "id": panel_id,
        "type": "stat",
        "title": title,
        "datasource": DS,
        "gridPos": position(x, y, width, 4),
        "fieldConfig": {
            "defaults": {
                "mappings": [
                    {
                        "type": "value",
                        "options": {
                            "0": {"text": "NÃO", "color": "red"},
                            "1": {"text": "SIM", "color": "green"},
                        },
                    }
                ]
            },
            "overrides": [],
        },
        "options": {
            "colorMode": "background",
            "reduceOptions": REDUCE_LAST,
        },
        "targets": [target(metric)],
    }


panels = [
    {
        "id": 1,
        "type": "table",
        "title": "Probabilidade estimada de violação do SLO — próximos 60 min",
        "description": (
            "Estimativa percentual do modelo para cada serviço; não é calibrada. "
            "Confira a coluna de origem: demo_synthetic identifica a linha "
            "criada apenas para demonstração."
        ),
        "datasource": DS,
        "gridPos": position(0, 0, 15, 8),
        "fieldConfig": {
            "defaults": {
                "unit": "percent",
                "decimals": 0,
                "thresholds": {
                    "mode": "absolute",
                    "steps": [
                        {"color": "green", "value": None},
                        {"color": "yellow", "value": 30},
                        {"color": "orange", "value": 60},
                        {"color": "red", "value": 80},
                    ],
                },
                "custom": {"cellOptions": {"type": "color-background"}},
            },
            "overrides": [],
        },
        "options": {
            "showHeader": True,
            "cellHeight": "sm",
            "sortBy": [{"displayName": "Probabilidade estimada (%)", "desc": True}],
        },
        "transformations": [
            {
                "id": "organize",
                "options": {
                    "excludeByName": {
                        "Time": True,
                        "__name__": True,
                        "instance": True,
                        "job": True,
                    },
                    "renameByName": {
                        "service": "Serviço",
                        "data_source": "Origem",
                        "Value": "Probabilidade estimada (%)",
                    },
                },
            }
        ],
        "targets": [
            target(
                "ai_slo_risk_score_percent",
                format="table",
                instant=True,
            )
        ],
    },
    status_panel(2, "Modelo SLO carregado", 15, 0, 5, "ai_slo_model_loaded"),
    status_panel(
        3,
        "Score disponível",
        20,
        0,
        4,
        "ai_slo_prediction_available",
    ),
    {
        "id": 4,
        "type": "text",
        "title": "Dynatrace Playground — demonstração",
        "datasource": DS,
        "gridPos": position(15, 4, 9, 8),
        "options": {
            "mode": "markdown",
            "content": (
                "Este dashboard apresenta o piloto de risco de SLO para dados "
                "exportados do **Dynatrace Playground**, usando um ensemble "
                "**Random Forest**. O horizonte é de 60 minutos; o SLO avaliado "
                "usa uma janela de 30 minutos.\n\n"
                "A linha `demo_synthetic` foi criada com métricas sintéticas "
                "somente para visualização. O score é experimental, **não é "
                "uma probabilidade calibrada nem risco operacional real**. "
                "Envie dados pela API para substituir a demonstração."
            ),
        },
    },
    {
        "id": 5,
        "type": "timeseries",
        "title": "Estimativa de risco SLO ao longo do tempo",
        "description": (
            "Séries separadas por serviço e origem. O score não é calibrado; "
            "a origem demo_synthetic indica dados de visualização."
        ),
        "datasource": DS,
        "gridPos": position(0, 8, 24, 9),
        "fieldConfig": {
            "defaults": {"unit": "percent", "min": 0, "max": 100},
            "overrides": [],
        },
        "options": LEGEND,
        "targets": [
            target(
                "ai_slo_risk_score_percent",
                legendFormat="{{service}} — {{data_source}}",
            )
        ],
    },
]

dashboard = {
    "title": "SRE Monitoring - Dynatrace Playground - Risco de SLO",
    "uid": "sre-monitoring-slo",
    "schemaVersion": 39,
    "version": 5,
    "editable": True,
    "time": {"from": "now-6h", "to": "now"},
    "refresh": "15s",
    "tags": ["dynatrace", "dynatrace-playground", "slo", "demo"],
    "panels": panels,
}

output_paths = [
    Path("deploy/grafana-dashboard.json"),
    Path("deploy/grafana/provisioned-dashboards/sre-monitoring-slo.json"),
]
for output_path in output_paths:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(dashboard, file, ensure_ascii=False, indent=2)
    print(f"Generated {output_path} with {len(panels)} Dynatrace SLO panels")
