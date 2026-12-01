from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

JOB_POSTINGS_FILE = RAW_DATA_DIR / "job_postings_by_sector.csv"
AI_TRACKER_FILE = RAW_DATA_DIR / "ai_tracker.csv"
FED_FUNDS_FILE = RAW_DATA_DIR / "fedfunds.csv"
WEEKLY_POSTINGS_FILE = PROCESSED_DATA_DIR / "weekly_sectors.csv"
WEEKLY_AI_SHARE_FILE = PROCESSED_DATA_DIR / "ai_share_weekly.csv"

CHATGPT_RELEASE_DATE = "2022-11-30"
GAP_MEASUREMENT_WEEKS = 52
VALIDATION_WEEKS = 12
MAIN_TRAINING_WINDOW = "A"
BASELINE_WEEKS = 12
PLACEBO_DATE = "2022-06-01"

TRAINING_WINDOWS = {
    "A": ("2021-01-01", "2022-11-29"),
    "B": ("2020-02-01", "2022-11-29"),
}

HIGH_EXPOSURE_SECTORS = [
    "Software Development", "Data & Analytics", "IT Systems & Solutions",
    "Marketing", "Media & Communications", "Customer Service",
    "Administrative Assistance", "Accounting", "Banking & Finance",
    "Insurance", "Legal", "Human Resources", "Medical Information",
]

LOW_EXPOSURE_SECTORS = [
    "Nursing", "Construction", "Cleaning & Sanitation",
    "Food Preparation & Service", "Driving", "Loading & Stocking",
    "Personal Care & Home Health", "Childcare", "Dental",
    "Installation & Maintenance", "Production & Manufacturing",
    "Physicians & Surgeons", "Therapy", "Security & Public Safety",
    "Hospitality & Tourism", "Medical Technician",
]


def get_exposure_label(sector_name):
    if sector_name in HIGH_EXPOSURE_SECTORS:
        return "high"
    if sector_name in LOW_EXPOSURE_SECTORS:
        return "low"
    return "unlabeled"
