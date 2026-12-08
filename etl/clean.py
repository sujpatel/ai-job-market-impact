'''
Cleans and merges the raw data. 
It reads data/raw/ (Indeed postings, Indeed AI tracker, FRED interest rate, Eloundou scores)
It writes data/processed/weekly_sectors.csv, sector_exposure_scores.csv, ai_share_weekly.csv
'''


import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config


def load_daily_postings():
    postings = pd.read_csv(config.JOB_POSTINGS_FILE, parse_dates=["date"])
    
    postings = postings[(postings["jobcountry"] == "US") & (postings["variable"] == "total postings")]
    
    postings = postings.rename(columns={"display_name": "sector", "indeed_job_postings_index": "postings"})
    
    return postings[["date", "sector", "postings"]].drop_duplicates(["date", "sector"])


def resample_to_weekly(daily_postings):
    weekly_postings = (
        daily_postings.set_index("date")
        .groupby("sector")["postings"]
        .resample("W-SUN")
        .mean()
        .reset_index()
    )
    weekly_postings["postings"] = weekly_postings.groupby("sector")["postings"].transform(
        lambda sector_series: sector_series.interpolate(limit=2)
    )
    weekly_postings = weekly_postings.dropna(subset=["postings"])
    
    first_day_of_data = daily_postings["date"].min()
    
    weekly_postings = weekly_postings[weekly_postings["date"] - pd.Timedelta(days=6) >= first_day_of_data]
    
    last_day_of_data = daily_postings["date"].max()
    
    if last_day_of_data.dayofweek != 6:
        weekly_postings = weekly_postings[weekly_postings["date"] < last_day_of_data]
    return weekly_postings


def load_monthly_fed_rate():
    fed_rate = pd.read_csv(config.FED_FUNDS_FILE, parse_dates=["observation_date"])
    return fed_rate.rename(columns={"observation_date": "month", "FEDFUNDS": "fed_rate"})


def add_fed_rate(weekly_postings, monthly_fed_rate):
    
    weekly_postings["month"] = weekly_postings["date"].dt.to_period("M").dt.to_timestamp()
    
    merged = weekly_postings.merge(monthly_fed_rate, on="month", how="left")
    merged = merged.sort_values(["sector", "date"])
    merged["fed_rate"] = merged.groupby("sector")["fed_rate"].ffill()
    
    return merged.drop(columns="month")


def build_weekly_ai_share():
    
    ai_share = pd.read_csv(config.AI_TRACKER_FILE, parse_dates=["date"])
    ai_share = ai_share[ai_share["jobcountry"] == "US"][["date", "AI_share_postings"]]
    
    return ai_share.set_index("date").resample("W-SUN").mean().dropna().reset_index()


def build_sector_exposure_scores():
    occupation_scores = pd.read_csv(config.OCCUPATION_EXPOSURE_FILE)
    occupation_codes = occupation_scores["O*NET-SOC Code"]
    sector_rows = []
    for sector_name, code_prefixes in config.SECTOR_TO_OCCUPATION_CODES.items():
        matched_occupations = occupation_scores[occupation_codes.str.startswith(tuple(code_prefixes))]
        assert len(matched_occupations) > 0, f"No occupations matched for {sector_name}"
        sector_rows.append({
            "sector": sector_name,
            "matched_occupations": len(matched_occupations),
            "exposure_score": matched_occupations[config.EXPOSURE_SCORE_COLUMN].mean(),
        })
    sector_exposure = pd.DataFrame(sector_rows)
    sector_exposure["exposure"] = pd.qcut(
        sector_exposure["exposure_score"].rank(method="first"), 3, labels=config.EXPOSURE_GROUP_LABELS
    ).astype(str)
    return sector_exposure.sort_values("exposure_score", ascending=False).reset_index(drop=True)


def check_weekly_postings(weekly_postings):
    weeks_per_sector = weekly_postings.groupby("sector").size()
    assert weeks_per_sector.nunique() == 1, "Sectors have different numbers of weeks"
    assert weekly_postings[["postings", "fed_rate"]].notna().all().all(), "Missing values remain"
    return weeks_per_sector.iloc[0]


def main():
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    weekly_postings = resample_to_weekly(load_daily_postings())
    weekly_postings = add_fed_rate(weekly_postings, load_monthly_fed_rate())
    sector_exposure = build_sector_exposure_scores()
    sector_exposure.to_csv(config.SECTOR_EXPOSURE_FILE, index=False)
    assert set(sector_exposure["sector"]) == set(weekly_postings["sector"]), "Exposure mapping does not cover every sector"
    weekly_postings = weekly_postings.merge(sector_exposure[["sector", "exposure_score", "exposure"]], on="sector")
    weekly_postings["post_chatgpt"] = weekly_postings["date"] >= pd.Timestamp(config.CHATGPT_RELEASE_DATE)
    weekly_postings = weekly_postings.sort_values(["sector", "date"]).reset_index(drop=True)
    weeks_per_sector = check_weekly_postings(weekly_postings)
    weekly_postings.to_csv(config.WEEKLY_POSTINGS_FILE, index=False)

    weekly_ai_share = build_weekly_ai_share()
    weekly_ai_share.to_csv(config.WEEKLY_AI_SHARE_FILE, index=False)

    sector_exposure_counts = weekly_postings.drop_duplicates("sector")["exposure"].value_counts().to_dict()
    print(f"Saved {config.WEEKLY_POSTINGS_FILE.name}: {len(weekly_postings)} rows, "
          f"{weekly_postings['sector'].nunique()} sectors, {weeks_per_sector} weeks each "
          f"({weekly_postings['date'].min().date()} to {weekly_postings['date'].max().date()})")
    print(f"Exposure groups: {sector_exposure_counts}")
    print(f"Saved {config.WEEKLY_AI_SHARE_FILE.name}: {len(weekly_ai_share)} weeks")


if __name__ == "__main__":
    main()
