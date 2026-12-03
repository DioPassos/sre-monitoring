"""Run the Dynatrace SLO-risk XGBoost training pipeline."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mlops" / "src"))
from train_slo import main  # noqa: E402


if __name__ == "__main__":
    print("Training the Dynatrace 60-minute XGBoost SLO-risk pilot")
    main()
