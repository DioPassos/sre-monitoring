import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCRIPTS = [
    "mlops/src/export_metrics.py",
    "mlops/src/prepare_data.py",
    "mlops/src/create_features.py",
    "mlops/src/train.py",
]

print("\n===================================")
print(" AI CLOUD MONITORING - MLOPS PIPELINE")
print("===================================\n")

for script in SCRIPTS:
    print(f"\n>>> Running {script}\n")

    result = subprocess.run(
        [sys.executable, script],
        cwd=ROOT
    )

    if result.returncode != 0:
        print(f"\nPIPELINE FAILED at {script}")
        sys.exit(result.returncode)

    print(f"\nSUCCESS: {script}")

print("\n===================================")
print(" MLOPS PIPELINE COMPLETED")
print("===================================")
