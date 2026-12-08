'''
This runs the whole project in this order:
1. etl/clean.py (cleans and merges the raw data)
2. analysis/counterfactual.py (main analysis: baseline, placebo test, Ridge)
3. analysis/forecast.py (6 and 12 month forecasts)
4. analysis/clustering.py (PCA + K-means clustering)
5. analysis/visualize.py (makes all the charts)
all of the results are saved to outputs 
'''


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
