import json

DS = {"type": "prometheus", "uid": "${DS_PROMETHEUS}"}
STEPS = [
    {"color": "green", "value": None},
    {"color": "orange", "value": 60},
    {"color": "red", "value": 80},
]
RED = {"calcs": ["lastNotNull"], "fields": "", "values": False}
LEG = {"legend": {"displayMode": "list", "placement": "bottom"},
       "tooltip": {"mode": "multi"}}


def tgt(expr, legend=None, ref="A"):
    t = {"refId": ref, "datasource": DS, "expr": expr}
    if legend:
        t["legendFormat"] = legend
    return t


def pos(x, y, w, h):
    return {"x": x, "y": y, "w": w, "h": h}


def gauge(i, title, x, expr):
    fc = {"defaults": {"unit": "percent", "min": 0, "max": 100,
          "thresholds": {"mode": "absolute", "steps": STEPS}},
          "overrides": []}
    return {"id": i, "type": "gauge", "title": title, "datasource": DS,
            "gridPos": pos(x, 0, 5, 7), "fieldConfig": fc,
            "options": {"reduceOptions": RED}, "targets": [tgt(expr)]}


def series(i, title, y, w, targets, fc, desc, x=0):
    return {"id": i, "type": "timeseries", "title": title,
            "description": desc, "datasource": DS,
            "gridPos": pos(x, y, w, 9), "fieldConfig": fc,
            "options": LEG, "targets": targets}


PCT = {"defaults": {"unit": "percent", "min": 0, "max": 100},
       "overrides": []}
ERR = {"defaults": {"unit": "none", "min": 0, "decimals": 1},
       "overrides": []}

cpu5 = '100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])))'
ram = '100 * (1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)'
disk = ('100 * (1 - node_filesystem_avail_bytes{mountpoint="/"} / '
        'node_filesystem_size_bytes{mountpoint="/"})')
cur = "ai_current_cpu_usage_percent"
pred = "ai_predicted_cpu_usage_percent"

panels = [
    gauge(1, "CPU moyen 5 min (vu par l'IA)", 0, cpu5),
    gauge(2, "RAM utilisée", 5, ram),
    gauge(3, "Disque utilisé (/)", 10, disk),
    gauge(4, "Prédiction IA : CPU dans 5 min", 15, pred),
    {"id": 5, "type": "stat", "title": "Modèle en service", "datasource": DS,
     "gridPos": pos(20, 0, 4, 4),
     "fieldConfig": {"defaults": {"color": {"mode": "fixed",
                     "fixedColor": "blue"}}, "overrides": []},
     "options": {"textMode": "name", "colorMode": "background",
                 "reduceOptions": RED},
     "targets": [tgt("ai_model_info", "version {{version}}")]},
    {"id": 6, "type": "stat", "title": "L'API lit Prometheus",
     "datasource": DS, "gridPos": pos(20, 4, 4, 3),
     "fieldConfig": {"defaults": {"mappings": [{"type": "value", "options": {
         "0": {"text": "NON", "color": "red"},
         "1": {"text": "OUI", "color": "green"}}}]}, "overrides": []},
     "options": {"colorMode": "background", "reduceOptions": RED},
     "targets": [tgt("ai_prometheus_reachable")]},
    series(7, "CPU réel et prédiction de l'IA (pour dans 5 min)", 7, 24,
           [tgt(cur, "CPU réel (moyenne 5 min)"),
            tgt(pred, "Prédiction de l'IA pour dans 5 min", "B")], PCT,
           "La prédiction est en avance de 5 minutes : "
           "elle annonce la moyenne des 5 prochaines minutes."),
    series(8, "Vérification : prédiction faite 5 min avant vs réalité", 16,
           24,
           [tgt(cur, "CPU réel"),
            tgt(pred + " offset 5m", "Prédiction faite 5 min avant", "B")],
           PCT, "Si les deux courbes se superposent, l'IA avait vu juste."),
    series(9, "Erreur réelle : IA vs persistance (points de %)", 25, 16,
           [tgt("abs(" + cur + " - (" + pred + " offset 5m))",
                "Erreur de l'IA"),
            tgt("abs(" + cur + " - (" + cur + " offset 5m))",
                "Erreur de la persistance (ce sera comme maintenant)", "B")],
           ERR, "Plus la courbe est basse, meilleure est la prédiction. "
           "L'IA doit rester sous la persistance."),
    {"id": 10, "type": "stat",
     "title": "Espace disque libre prévu dans 3 jours",
     "description": "Tendance des 6 dernières heures prolongée en ligne "
                    "droite (predict_linear, sans IA). Négatif = disque "
                    "plein avant 3 jours.",
     "datasource": DS, "gridPos": pos(16, 25, 8, 9),
     "fieldConfig": {"defaults": {"unit": "bytes", "thresholds": {
         "mode": "absolute", "steps": [
             {"color": "red", "value": None},
             {"color": "orange", "value": 0},
             {"color": "green", "value": 2000000000}]}}, "overrides": []},
     "options": {"colorMode": "background", "reduceOptions": RED},
     "targets": [tgt('predict_linear(node_filesystem_avail_bytes'
                     '{mountpoint="/"}[6h], 3 * 24 * 3600)')]},
]

dash = {
    "__inputs": [{"name": "DS_PROMETHEUS", "label": "Prometheus",
                  "type": "datasource", "pluginId": "prometheus",
                  "pluginName": "Prometheus"}],
    "title": "AI Cloud Monitoring", "uid": "ai-cloud-monitoring",
    "schemaVersion": 39, "version": 1, "editable": True,
    "time": {"from": "now-30m", "to": "now"}, "refresh": "15s",
    "tags": ["mlops", "ai-cloud-monitoring"], "panels": panels,
}

out = "deploy/grafana-dashboard.json"
with open(out, "w") as f:
    json.dump(dash, f, ensure_ascii=False, indent=2)
print("Écrit :", out, "|", len(panels), "panneaux")
