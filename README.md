# AI's Impact on Job Postings by Sector

CS 439 Fall 2026 final project - Sujay Patel

Looks at whether job postings in sectors more exposed to AI dropped more than other sectors after ChatGPT came out (Nov 30, 2022), after accounting for interest rates and trends that were already happening.

## How to run

Requires Python 3.11+

```
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs every step in order and recreates `data/processed/` and `outputs/`. Takes about a minute and a half.

## Data

All in `data/raw/`:

- `job_postings_by_sector.csv` - Indeed Hiring Lab job postings index for 47 US sectors, daily (https://github.com/hiring-lab/job_postings_tracker)
- `fedfunds.csv` - federal funds rate from FRED (https://fred.stlouisfed.org/series/FEDFUNDS)
- `ai_tracker.csv` - Indeed Hiring Lab, % of postings that mention AI
- `eloundou_occupation_scores.csv` - AI exposure scores by occupation from Eloundou et al. (https://github.com/openai/GPTs-are-GPTs)

## Code

- `config.py` - dates, settings, and the sector to occupation code mapping
- `etl/clean.py` - turns daily data into weekly, adds interest rates and exposure scores
- `analysis/counterfactual.py` - Ridge model, difference-in-differences, placebo test, t-tests
- `analysis/forecast.py` - 6 and 12 month forecasts
- `analysis/clustering.py` - PCA and K-Means
- `analysis/visualize.py` - makes the charts

## Results

Everything ends up in `outputs/`. The main numbers are in `results_summary.csv`, and the charts are `chart1` through `chart6`.
