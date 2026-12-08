'''
This forecasts each sector 6 and 12 months ahead.
Fits a Ridge model on the most recent 52 weeks (time trend + interest rate), holding the rate at its latest value.
These are simple trend projections and not confident predictions.
It reads data/processed/weekly_sectors.csv
It writes outputs/forecasts.csv
'''


import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from analysis.counterfactual import build_ridge_model

FEATURE_COLUMNS = ["week_number", "fed_rate"]


def add_week_number(rows, first_date):
    rows = rows.copy()
    
    rows["week_number"] = (rows["date"] - first_date).dt.days / 7
    
    return rows


def validate_on_last_weeks(recent_rows):
    fit_rows = recent_rows.iloc[:-config.VALIDATION_WEEKS]
    
    validation_rows = recent_rows.iloc[-config.VALIDATION_WEEKS:]

    model = build_ridge_model(fit_rows[FEATURE_COLUMNS].to_numpy(), fit_rows["postings"])
    
    validation_predictions = model.predict(validation_rows[FEATURE_COLUMNS].to_numpy())

    mae = mean_absolute_error(validation_rows["postings"], validation_predictions)
    
    rmse = np.sqrt(mean_squared_error(validation_rows["postings"], validation_predictions))
    return mae, rmse


def build_future_weeks(recent_rows, weeks_ahead):
    last_date = recent_rows["date"].iloc[-1]
    
    future_dates = [last_date + pd.Timedelta(weeks=week) for week in range(1, weeks_ahead + 1)]
    return pd.DataFrame({"date": future_dates, "fed_rate": recent_rows["fed_rate"].iloc[-1]})


def forecast_sector(sector_postings):
    recent_rows = sector_postings.tail(config.FORECAST_TRAINING_WEEKS)
    first_date = recent_rows["date"].iloc[0]
    recent_rows = add_week_number(recent_rows, first_date)

    mae, rmse = validate_on_last_weeks(recent_rows)

    model = build_ridge_model(recent_rows[FEATURE_COLUMNS].to_numpy(), recent_rows["postings"])
    longest_horizon = max(config.FORECAST_HORIZON_WEEKS.values())
    
    future_rows = add_week_number(build_future_weeks(recent_rows, longest_horizon), first_date)
    future_predictions = model.predict(future_rows[FEATURE_COLUMNS].to_numpy())

    current_postings = recent_rows["postings"].iloc[-1]
    sector_forecast = {
        "sector": sector_postings["sector"].iloc[0],
        "exposure": sector_postings["exposure"].iloc[0],
        "current_date": recent_rows["date"].iloc[-1].date(),
        "current_postings": current_postings,
    }
    
    for horizon_name, weeks_ahead in config.FORECAST_HORIZON_WEEKS.items():
        forecast_value = future_predictions[weeks_ahead - 1]
        
        sector_forecast[f"forecast_{horizon_name}"] = forecast_value
        sector_forecast[f"change_{horizon_name}_percent"] = (forecast_value / current_postings - 1) * 100
        
    sector_forecast["validation_mae"] = mae
    sector_forecast["validation_rmse"] = rmse
    return sector_forecast


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    weekly_postings = pd.read_csv(config.WEEKLY_POSTINGS_FILE, parse_dates=["date"])

    sector_forecasts = [forecast_sector(sector_postings) for _, sector_postings in weekly_postings.groupby("sector")]
    
    forecasts = pd.DataFrame(sector_forecasts).sort_values("change_12_months_percent").reset_index(drop=True)
    forecasts.to_csv(config.OUTPUTS_DIR / "forecasts.csv", index=False)

    pd.set_option("display.width", 250)
    
    print(forecasts.round(2).to_string(index=False))
    print()
    
    print(forecasts.groupby("exposure")[["change_6_months_percent", "change_12_months_percent"]].mean().round(2))


if __name__ == "__main__":
    main()
