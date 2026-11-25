"""Export du jeu de donnees de reference depuis Prometheus, avec verification des trous.

Cas normal (apres la collecte) : la periode est lue dans mlops/data/load_phases.csv
    .venv/bin/python mlops/src/export_reference.py

Test sur une periode choisie a la main, sans fichier de phases :
    .venv/bin/python mlops/src/export_reference.py --start 2026-11-24T12:20:40Z \
        --end 2026-11-24T12:33:00Z --no-phases --output-dir mlops/data/test_export
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CPU_QUERY, PROMETHEUS_BASE_URL, STEP_SECONDS  # noqa: E402

MAX_GAP_SECONDS = 30  # plus de 30 s entre deux releves = un trou


def prometheus(path, params):
    url = f"{PROMETHEUS_BASE_URL}{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = json.loads(response.read())
    if data.get("status") != "success":
        raise RuntimeError(f"Requete Prometheus en echec : {data}")
    return data["data"]["result"]


def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phases", default="mlops/data/load_phases.csv")
    parser.add_argument("--no-phases", action="store_true")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--output-dir", default="mlops/reference")
    args = parser.parse_args()

    # 1) Periode a exporter
    phases = None
    if not args.no_phases:
        phases = pd.read_csv(args.phases)
        if "end" not in phases["level"].values:
            print("ERREUR : la collecte n'est pas terminee (pas de ligne 'end' dans le fichier des phases).")
            sys.exit(1)
        start = parse_time(phases["phase_start_utc"].iloc[0])
        end = parse_time(phases.loc[phases["level"] == "end", "phase_start_utc"].iloc[0])
    if args.start:
        start = parse_time(args.start)
    if args.end:
        end = parse_time(args.end)
    duration = int((end - start).total_seconds())
    print(f"Periode exportee : {start.isoformat()} -> {end.isoformat()} ({duration // 60} min)")

    # 2) CPU moyen (meme requete que l'API), un point toutes les 15 s
    result = prometheus("/api/v1/query_range", {
        "query": CPU_QUERY, "start": start.timestamp(), "end": end.timestamp(), "step": f"{STEP_SECONDS}s",
    })
    if not result:
        print("ERREUR : Prometheus n'a renvoye aucune donnee CPU pour cette periode.")
        sys.exit(1)
    df = pd.DataFrame(result[0]["values"], columns=["ts", "cpu_usage_percent"])
    df["ts"] = df["ts"].astype(float)
    df["cpu_usage_percent"] = df["cpu_usage_percent"].astype(float)

    # 3) Verification des trous sur les releves bruts de node_exporter
    raw = prometheus("/api/v1/query", {"query": f'up{{job="node"}}[{duration}s]', "time": end.timestamp()})
    samples = [(float(t), v) for t, v in raw[0]["values"]] if raw else []
    times = [t for t, _ in samples if t >= start.timestamp()]
    gaps = [b - a for a, b in zip(times, times[1:])]
    max_gap = max(gaps) if gaps else float("inf")
    down = sum(1 for t, v in samples if t >= start.timestamp() and v != "1")
    expected = duration // STEP_SECONDS + 1

    print(f"Points CPU exportes   : {len(df)} (attendus : {expected})")
    print(f"Releves node_exporter : {len(times)} | plus grand ecart : {max_gap:.1f} s | releves en echec : {down}")

    problems = []
    if len(df) < expected - 1:
        problems.append(f"il manque des points CPU ({len(df)} au lieu de {expected})")
    if max_gap > MAX_GAP_SECONDS:
        problems.append(f"trou de {max_gap:.0f} s dans les releves (maximum autorise : {MAX_GAP_SECONDS} s)")
    if down:
        problems.append(f"{down} releve(s) en echec (node_exporter injoignable)")
    if problems:
        print("ERREUR : donnees incompletes, export refuse :")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    # 4) Ajout du cycle et du niveau de charge appliques (pour le decoupage par cycle)
    df["timestamp"] = pd.to_datetime(df["ts"], unit="s", utc=True).astype("datetime64[ns, UTC]")
    if phases is not None:
        ph = phases[phases["level"] != "end"].copy()
        ph["timestamp"] = pd.to_datetime(ph["phase_start_utc"], utc=True).astype("datetime64[ns, UTC]")
        ph["cycle"] = ph["cycle"].astype(int)
        df = pd.merge_asof(df.sort_values("timestamp"), ph[["timestamp", "cycle", "level"]].sort_values("timestamp"),
                           on="timestamp", direction="backward")
    else:
        df["cycle"], df["level"] = -1, "unknown"

    # 5) Ecriture du jeu de donnees + carte d'identite (metadata)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "cpu_reference.csv"
    df[["timestamp", "cpu_usage_percent", "cycle", "level"]].to_csv(csv_path, index=False)
    sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if phases is not None:
        shutil.copy(args.phases, out / "load_phases.csv")
    metadata = {
        "start_utc": start.isoformat(), "end_utc": end.isoformat(), "points": len(df),
        "step_seconds": STEP_SECONDS, "max_gap_seconds": max_gap, "cpu_query": CPU_QUERY,
        "sha256": sha256, "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"Export reussi : {csv_path}")
    print(f"Empreinte sha256 : {sha256}")
    print(df.groupby(["cycle", "level"], sort=False).size().to_string())


if __name__ == "__main__":
    main()
