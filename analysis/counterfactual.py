'''
This is the main analysis. It estimates how much AI-exposed sectors changed after ChatGPT.
- Baseline: before/after comparison of high vs. low exposure sectors
- Main result: placebo test at a fake date (June 1, 2022), subtracted from the real ChatGPT comparison
- Secondary: per-sector Ridge regression with interest rate as input, trained on pre-ChatGPT data
Groups are compared with Welch's t-test
It reads data/processed/weekly_sectors.csv
It writes outputs/results_summary.csv, direct_comparison.csv, sector_gaps.csv, counterfactual_predictions.csv
'''


import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

FEATURE_COLUMNS = ["fed_rate"]
CANDIDATE_ALPHAS = np.logspace(-3, 3, 25)


def fit_ridge_closed_form(features, target, alpha):
    feature_means = features.mean(axis=0)
    target_mean = target.mean()
    centered_features = features - feature_means
    identity = np.eye(features.shape[1])
    weights = np.linalg.solve(
        centered_features.T @ centered_features + alpha * identity,
        centered_features.T @ (target - target_mean),
    )
    intercept = target_mean - feature_means @ weights
    return weights, intercept


def compute_r2(actual, predicted):
    residual_sum_of_squares = np.sum((actual - predicted) ** 2)
    total_sum_of_squares = np.sum((actual - actual.mean()) ** 2)
    return 1 - residual_sum_of_squares / total_sum_of_squares


def choose_best_alpha(scaled_features, target):
    time_series_splits = list(TimeSeriesSplit(n_splits=5).split(scaled_features))
    best_alpha = None
    best_average_score = -np.inf
    for alpha in CANDIDATE_ALPHAS:
        fold_scores = []
        for earlier_weeks, later_weeks in time_series_splits:
            weights, intercept = fit_ridge_closed_form(scaled_features[earlier_weeks], target[earlier_weeks], alpha)
            fold_predictions = scaled_features[later_weeks] @ weights + intercept
            fold_scores.append(compute_r2(target[later_weeks], fold_predictions))
        average_score = np.mean(fold_scores)
        if average_score > best_average_score:
            best_alpha = alpha
            best_average_score = average_score
    return best_alpha


def build_ridge_model(features, target):
    scaler = StandardScaler().fit(features)
    scaled_features = scaler.transform(features)
    target = np.asarray(target)
    best_alpha = choose_best_alpha(scaled_features, target)
    ridge = Ridge(alpha=best_alpha).fit(scaled_features, target)
    return make_pipeline(scaler, ridge)


def validate_on_last_pre_chatgpt_weeks(training_rows):
    fit_rows = training_rows.iloc[:-config.VALIDATION_WEEKS]
    validation_rows = training_rows.iloc[-config.VALIDATION_WEEKS:]

    model = build_ridge_model(fit_rows[FEATURE_COLUMNS].to_numpy(), fit_rows["postings"])
    validation_predictions = model.predict(validation_rows[FEATURE_COLUMNS].to_numpy())

    mae = mean_absolute_error(validation_rows["postings"], validation_predictions)
    rmse = np.sqrt(mean_squared_error(validation_rows["postings"], validation_predictions))

    return mae, rmse


def run_sector_counterfactual(sector_postings, training_start, training_end):
    chatgpt_date = pd.Timestamp(config.CHATGPT_RELEASE_DATE)

    is_training_week = sector_postings["date"].between(pd.Timestamp(training_start), pd.Timestamp(training_end))
    training_rows = sector_postings[is_training_week]
    post_chatgpt_rows = sector_postings[sector_postings["date"] >= chatgpt_date].copy()

    mae, rmse = validate_on_last_pre_chatgpt_weeks(training_rows)

    model = build_ridge_model(training_rows[FEATURE_COLUMNS].to_numpy(), training_rows["postings"])
    post_chatgpt_rows["predicted"] = model.predict(post_chatgpt_rows[FEATURE_COLUMNS].to_numpy())

    post_chatgpt_rows["gap_percent"] = (
        (post_chatgpt_rows["postings"] - post_chatgpt_rows["predicted"]) / post_chatgpt_rows["predicted"] * 100
    )

    first_year_rows = post_chatgpt_rows.head(config.GAP_MEASUREMENT_WEEKS)
    sector_summary = {
        "sector": sector_postings["sector"].iloc[0],
        "exposure": sector_postings["exposure"].iloc[0],
        "gap_percent": first_year_rows["gap_percent"].mean(),
        "validation_mae": mae,
        "validation_rmse": rmse,
        "ridge_alpha": model[-1].alpha,
    }
    return post_chatgpt_rows, sector_summary


def run_all_sectors(weekly_postings, window_name):
    training_start, training_end = config.TRAINING_WINDOWS[window_name]
    all_predictions = []
    all_sector_summaries = []
    for _, sector_postings in weekly_postings.groupby("sector"):
        predictions, sector_summary = run_sector_counterfactual(sector_postings, training_start, training_end)
        all_predictions.append(predictions)
        all_sector_summaries.append(sector_summary)
    predictions = pd.concat(all_predictions)[["sector", "date", "exposure", "postings", "predicted", "gap_percent"]]
    sector_gaps = pd.DataFrame(all_sector_summaries).sort_values("gap_percent").reset_index(drop=True)
    return predictions, sector_gaps


def percent_change_around_date(sector_postings, event_date, weeks_after):
    event_date = pd.Timestamp(event_date)
    baseline_start = event_date - pd.Timedelta(weeks=config.BASELINE_WEEKS)
    baseline_rows = sector_postings[(sector_postings["date"] >= baseline_start) & (sector_postings["date"] < event_date)]
    after_rows = sector_postings[sector_postings["date"] >= event_date].head(weeks_after)
    return (after_rows["postings"].mean() / baseline_rows["postings"].mean() - 1) * 100


def count_weeks_between_placebo_and_chatgpt(weekly_postings):
    one_sector_dates = weekly_postings.drop_duplicates("date")["date"]
    placebo_date = pd.Timestamp(config.PLACEBO_DATE)
    chatgpt_date = pd.Timestamp(config.CHATGPT_RELEASE_DATE)
    return int(((one_sector_dates >= placebo_date) & (one_sector_dates < chatgpt_date)).sum())


def run_direct_comparison(weekly_postings):
    short_window_weeks = count_weeks_between_placebo_and_chatgpt(weekly_postings)
    sector_rows = []
    for sector_name, sector_postings in weekly_postings.groupby("sector"):
        change_first_year = percent_change_around_date(
            sector_postings, config.CHATGPT_RELEASE_DATE, config.GAP_MEASUREMENT_WEEKS)
        change_short_window = percent_change_around_date(
            sector_postings, config.CHATGPT_RELEASE_DATE, short_window_weeks)
        placebo_change = percent_change_around_date(
            sector_postings, config.PLACEBO_DATE, short_window_weeks)
        sector_rows.append({
            "sector": sector_name,
            "exposure": sector_postings["exposure"].iloc[0],
            "change_first_year": change_first_year,
            "change_short_window": change_short_window,
            "placebo_change": placebo_change,
            "change_beyond_placebo": change_short_window - placebo_change,
        })
    return pd.DataFrame(sector_rows), short_window_weeks


def compare_exposure_groups(sector_results, value_column, test_name):
    high_values = sector_results.loc[sector_results["exposure"] == "high", value_column]
    low_values = sector_results.loc[sector_results["exposure"] == "low", value_column]
    t_statistic, p_value = stats.ttest_ind(high_values, low_values, equal_var=False)
    return {
        "test": test_name,
        "high_exposure_sectors": len(high_values),
        "low_exposure_sectors": len(low_values),
        "mean_high_percent": high_values.mean(),
        "mean_low_percent": low_values.mean(),
        "difference_high_minus_low": high_values.mean() - low_values.mean(),
        "t_statistic": t_statistic,
        "p_value": p_value,
    }


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    weekly_postings = pd.read_csv(config.WEEKLY_POSTINGS_FILE, parse_dates=["date"])
    summary_rows = []

    for window_name, (training_start, training_end) in config.TRAINING_WINDOWS.items():
        predictions, sector_gaps = run_all_sectors(weekly_postings, window_name)
        test_name = f"Ridge (rates only), window {window_name}: {training_start} to {training_end}, first 52 weeks"
        summary_rows.append(compare_exposure_groups(sector_gaps, "gap_percent", test_name))
        
        if window_name == config.MAIN_TRAINING_WINDOW:
            predictions.to_csv(config.OUTPUTS_DIR / "counterfactual_predictions.csv", index=False)
            sector_gaps.to_csv(config.OUTPUTS_DIR / "sector_gaps.csv", index=False)

    direct_results, short_window_weeks = run_direct_comparison(weekly_postings)
    direct_results.to_csv(config.OUTPUTS_DIR / "direct_comparison.csv", index=False)
    summary_rows.append(compare_exposure_groups(
        direct_results, "change_first_year",
        f"Direct comparison, ChatGPT date, first {config.GAP_MEASUREMENT_WEEKS} weeks"))
    summary_rows.append(compare_exposure_groups(
        direct_results, "change_short_window",
        f"Direct comparison, ChatGPT date, first {short_window_weeks} weeks"))
    summary_rows.append(compare_exposure_groups(
        direct_results, "placebo_change",
        f"Placebo, fake date {config.PLACEBO_DATE}, first {short_window_weeks} weeks"))
    summary_rows.append(compare_exposure_groups(
        direct_results, "change_beyond_placebo",
        f"Placebo-adjusted (real minus placebo), {short_window_weeks} weeks"))

    results_summary = pd.DataFrame(summary_rows)
    results_summary.to_csv(config.OUTPUTS_DIR / "results_summary.csv", index=False)

    pd.set_option("display.width", 250)
    print(results_summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
