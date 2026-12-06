import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

PIPELINE_STEPS = [
    "etl/clean.py",
    "analysis/counterfactual.py",
    "analysis/forecast.py",
    "analysis/clustering.py",
    "analysis/visualize.py",
]


def main():
    for step in PIPELINE_STEPS:
        print(f"\n===== Running {step} =====")
        subprocess.run([sys.executable, str(PROJECT_DIR / step)], check=True, cwd=PROJECT_DIR)
    print("\nDone. Results are in outputs/")


if __name__ == "__main__":
    main()
