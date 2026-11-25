#!/usr/bin/env bash
# Charge CPU reproductible pour le jeu de donnees de reference AI Cloud Monitoring
# Cycles : faible (25%) -> moyen (55%) -> fort (85%) -> [saturation 100%] -> repos
# Tous les paliers tournent en priorite basse (nice 19) pour proteger les services.
set -u
LOG=/home/ubuntu/ai-cloud-monitoring/mlops/data/load_phases.csv
CPUS=$(nproc)
echo "phase_start_utc,cycle,level,cpu_load_percent,duration_min" > "$LOG"

run_phase() {
  local cycle=$1 level=$2 load=$3 minutes=$4
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),$cycle,$level,$load,$minutes" >> "$LOG"
  echo "$(date -u +%H:%M:%S) UTC | cycle=$cycle | niveau=$level | charge=${load}% | duree=${minutes} min"
  if [ "$load" -eq 0 ]; then
    sleep "${minutes}m"
  else
    nice -n 19 stress-ng --cpu "$CPUS" --cpu-load "$load" --timeout "${minutes}m" --quiet
  fi
}

echo "Debut de la collecte : $(date -u) | $CPUS vCPU | duree prevue : 2h26"
run_phase 0 idle 0 8
#         cycle niveau      charge duree(min)
run_phase 1 low        25  8;  run_phase 1 medium 55 8;  run_phase 1 high 85 8;                                  run_phase 1 idle 0 8
run_phase 2 low        25  6;  run_phase 2 medium 55 10; run_phase 2 high 85 7;  run_phase 2 saturation 100 5;  run_phase 2 idle 0 9
run_phase 3 low        25 10;  run_phase 3 medium 55 6;  run_phase 3 high 85 9;                                  run_phase 3 idle 0 7
run_phase 4 low        25  7;  run_phase 4 medium 55 9;  run_phase 4 high 85 6;  run_phase 4 saturation 100 5;  run_phase 4 idle 0 10
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),end,end,0,0" >> "$LOG"
echo "Collecte terminee : $(date -u)"
