# Measuring AI's Impact on the Job Market by Sector

CS 439 Intro to Data Science, Fall 2026, final project. Sujay Patel (individual project).

This project measures how much job postings in AI-exposed sectors changed after ChatGPT was released (Nov 30, 2022), and how much of that change goes beyond trends that were already happening before ChatGPT.

**Main finding:** High-exposure sectors fell much more than low-exposure sectors after ChatGPT, but most of that gap was already underway before ChatGPT. After a placebo adjustment, the extra decline is about 2.2 percentage points and is not statistically significant (p = 0.128).

## How to run

Requires Python 3.11 or newer. No API keys or internet access are needed, since all data is included in `data/raw/`.

```
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs every step in order and recreates `data/processed/` and `outputs/`. It takes under a minute.

To run a single step instead, run its script directly, for example `python analysis/clustering.py`. Steps after `etl/clean.py` need its output, so run `clean.py` first.

## Pipeline

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `etl/clean.py` | Filters to US total postings, converts daily data to weekly, adds interest rates, builds sector AI exposure scores | `data/processed/weekly_sectors.csv`, `sector_exposure_scores.csv`, `ai_share_weekly.csv` |
| 2 | `analysis/counterfactual.py` | Main analysis: baseline comparison, placebo test, placebo-adjusted comparison, Ridge regression, Welch's t-tests | `outputs/results_summary.csv`, `direct_comparison.csv`, `sector_gaps.csv`, `counterfactual_predictions.csv` |
| 3 | `analysis/forecast.py` | Ridge forecasts for each sector 6 and 12 months ahead | `outputs/forecasts.csv` |
| 4 | `analysis/clustering.py` | PCA + K-Means clustering of sectors by posting pattern | `outputs/clusters.csv` |
| 5 | `analysis/visualize.py` | Creates all charts | `outputs/chart1_...png` to `chart6_...png` |

`config.py` holds the settings shared by every script: file paths, key dates (ChatGPT release, placebo date), training windows, and the sector-to-occupation mapping.

## Data

All raw data is in `data/raw/`:

| File | Description | Source |
|---|---|---|
| `job_postings_by_sector.csv` | Daily Indeed job postings index for US sectors (Feb 1, 2020 = 100) | Indeed Hiring Lab, https://github.com/hiring-lab/job_postings_tracker (`US/job_postings_by_sector_US.csv`), CC BY 4.0 |
| `ai_tracker.csv` | Share of job postings mentioning AI, by country | Indeed Hiring Lab, https://github.com/hiring-lab/ai-tracker (`AI_posting.csv`), CC BY 4.0 |
| `fedfunds.csv` | Monthly federal funds rate | FRED, Federal Reserve Bank of St. Louis, https://fred.stlouisfed.org/series/FEDFUNDS |
| `eloundou_occupation_scores.csv` | AI exposure scores for 923 occupations (uses the `human_rating_beta` column) | Eloundou et al. (2024), "GPTs are GPTs," renamed from https://github.com/openai/GPTs-are-GPTs/blob/main/data/occ_level.csv |

Sector exposure scores are the average Eloundou score of the occupations matched to each sector (mapping in `config.py`). Sectors are then split into thirds: high, middle, and low exposure.

## Results

The main numbers are in `outputs/results_summary.csv`:

| Test | High | Low | Difference | p-value |
|---|---|---|---|---|
| Baseline, 26 weeks after ChatGPT | -15.0% | -3.6% | -11.5 | < 0.001 |
| Placebo (fake date June 1, 2022), 26 weeks | -10.9% | -1.6% | -9.3 | < 0.001 |
| **Placebo-adjusted (main result)** | **-4.2%** | **-2.0%** | **-2.2** | **0.128** |

Charts:
1. `chart1_postings_over_time.png` - postings for six example sectors
2. `chart2_high_vs_low_exposure.png` - average postings for high vs. low exposure sectors
3. `chart3_ai_mentions.png` - share of US postings mentioning AI
4. `chart4_actual_vs_predicted.png` - actual postings vs. Ridge predictions (secondary model)
5. `chart5_sector_ranking.png` - sectors ranked by change beyond pre-existing trend (placebo-adjusted)
6. `chart6_pca_clusters.png` - sectors by posting pattern (PCA), colored by K-Means cluster

## References

- Eloundou, T., Manning, S., Mishkin, P., & Rock, D. (2024). GPTs are GPTs: Labor market impact potential of LLMs. *Science*.
- Indeed Hiring Lab. Job Postings Tracker and AI Tracker. https://github.com/hiring-lab
- Federal Reserve Bank of St. Louis. Federal Funds Effective Rate (FEDFUNDS). https://fred.stlouisfed.org/series/FEDFUNDS
- Claude (Anthropic) was used for planning, code assistance, and drafting.