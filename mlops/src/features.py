"""Configuration partagee entre l'entrainement et l'API (source unique).

Toute modification ici s'applique a la fois a l'entrainement et a l'API :
c'est ce qui evite le decalage entre entrainement et production
("training-serving skew").
"""
import os

# Adresse de base de Prometheus (sans /api/v1/...)
PROMETHEUS_BASE_URL = os.getenv("PROMETHEUS_BASE_URL", "http://127.0.0.1:9090")

# CPU moyen de la machine sur les 5 dernieres minutes, en %
CPU_QUERY = '100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])))'
# Meme mesure, mais telle qu'elle etait il y a un certain temps (ex : "1m", "5m")
CPU_QUERY_OFFSET = '100 * (1 - avg(rate(node_cpu_seconds_total{{mode="idle"}}[5m] offset {offset})))'

STEP_SECONDS = 15      # un point toutes les 15 s (= intervalle de collecte de Prometheus)
CHANGE_1M_STEPS = 4    # 4 x 15 s = 1 minute
CHANGE_5M_STEPS = 20   # 20 x 15 s = 5 minutes
HORIZON_STEPS = 20     # la cible est 20 x 15 s = 5 minutes plus tard

# Entrees du modele (dans cet ordre) et cible
FEATURES = ["cpu_usage_percent", "cpu_change_1m", "cpu_change_5m"]
TARGET = "cpu_target_5m"


def add_features(df):
    """Entrainement : ajoute les features et la cible a un tableau trie par temps, sans trous."""
    out = df.copy()
    cpu = out["cpu_usage_percent"]
    out["cpu_change_1m"] = cpu - cpu.shift(CHANGE_1M_STEPS)
    out["cpu_change_5m"] = cpu - cpu.shift(CHANGE_5M_STEPS)
    out[TARGET] = cpu.shift(-HORIZON_STEPS)
    return out


def live_features(cpu_now, cpu_1m_ago, cpu_5m_ago):
    """API : construit les memes features a partir de 3 valeurs lues dans Prometheus."""
    return {
        "cpu_usage_percent": cpu_now,
        "cpu_change_1m": cpu_now - cpu_1m_ago,
        "cpu_change_5m": cpu_now - cpu_5m_ago,
    }
