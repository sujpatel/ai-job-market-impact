'''
These are the settings shared by every script. It includes file paths, key dates, model settings, and the sector-to-occupation mapping.
'''


from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

JOB_POSTINGS_FILE = RAW_DATA_DIR / "job_postings_by_sector.csv"
AI_TRACKER_FILE = RAW_DATA_DIR / "ai_tracker.csv"
FED_FUNDS_FILE = RAW_DATA_DIR / "fedfunds.csv"
OCCUPATION_EXPOSURE_FILE = RAW_DATA_DIR / "eloundou_occupation_scores.csv"
SECTOR_EXPOSURE_FILE = PROCESSED_DATA_DIR / "sector_exposure_scores.csv"
WEEKLY_POSTINGS_FILE = PROCESSED_DATA_DIR / "weekly_sectors.csv"
WEEKLY_AI_SHARE_FILE = PROCESSED_DATA_DIR / "ai_share_weekly.csv"

CHATGPT_RELEASE_DATE = "2022-11-30"
GAP_MEASUREMENT_WEEKS = 52
VALIDATION_WEEKS = 12
MAIN_TRAINING_WINDOW = "A"
BASELINE_WEEKS = 12

# I picked this fake "event" date before ChatGPT existed. Any high-vs-low gap after it shows trends that were already happening.
PLACEBO_DATE = "2022-06-01"
FORECAST_TRAINING_WEEKS = 52
FORECAST_HORIZON_WEEKS = {"6_months": 26, "12_months": 52}

# I use window A (starting in 2021) to skip the COVID crash, and window B (all pre-ChatGPT data) as a robustness check.
TRAINING_WINDOWS = {
    "A": ("2021-01-01", "2022-11-29"),
    "B": ("2020-02-01", "2022-11-29"),
}

# I use the human-rated exposure score from Eloundou et al. and split sectors into thirds: low, middle, high.
EXPOSURE_SCORE_COLUMN = "human_rating_beta"
EXPOSURE_GROUP_LABELS = ["low", "middle", "high"]

# I matched each Indeed sector to O*NET occupation codes (or prefixes) by hand. A sector's score is the average of its matched occupations.
SECTOR_TO_OCCUPATION_CODES = {
    "Accounting": ["13-2011", "43-3031"],
    "Administrative Assistance": ["43-6011", "43-6014", "43-4171", "43-9061"],
    "Architecture": ["17-1011", "17-1012", "17-3011"],
    "Arts & Entertainment": ["27-1", "27-2"],
    "Aviation": ["53-2011", "53-2012", "53-2021", "53-2031", "49-3011"],
    "Banking & Finance": ["13-2051", "13-2052", "13-2072", "43-3071", "11-3031", "41-3031"],
    "Childcare": ["39-9011", "25-2011"],
    "Civil Engineering": ["17-2051", "17-3022"],
    "Cleaning & Sanitation": ["37-2011", "37-2012", "37-2019"],
    "Community & Social Service": ["21-1"],
    "Construction": ["47-1011", "47-2"],
    "Customer Service": ["43-4051"],
    "Data & Analytics": ["15-2051", "15-2041", "15-1242", "15-1243"],
    "Dental": ["29-1021", "29-1292", "31-9091"],
    "Driving": ["53-3032", "53-3033", "53-3052", "53-3053", "53-3054"],
    "Education & Instruction": ["25-1", "25-2021", "25-2031", "25-2051", "25-3"],
    "Electrical Engineering": ["17-2071", "17-2072", "17-3023"],
    "Food Preparation & Service": ["35-"],
    "Hospitality & Tourism": ["43-4081", "11-9081", "39-7011", "39-7012", "41-3041"],
    "Human Resources": ["13-1071", "11-3121", "43-4161"],
    "IT Infrastructure, Operations & Support": ["15-1231", "15-1232", "15-1241", "15-1244"],
    "IT Systems & Solutions": ["15-1211", "15-1212", "11-3021"],
    "Industrial Engineering": ["17-2112", "17-3026"],
    "Installation & Maintenance": ["49-"],
    "Insurance": ["13-2053", "13-1031", "41-3021", "43-9041"],
    "Legal": ["23-"],
    "Loading & Stocking": ["53-7062", "53-7064", "53-7065"],
    "Logistic Support": ["13-1081", "43-5011", "43-5071", "11-3071"],
    "Management": ["11-1"],
    "Marketing": ["13-1161", "11-2011", "11-2021"],
    "Mechanical Engineering": ["17-2141", "17-3027"],
    "Media & Communications": ["27-3", "27-4"],
    "Medical Information": ["29-2072", "29-9021", "43-6013"],
    "Medical Technician": ["29-2011", "29-2012", "29-2032", "29-2034", "29-2055"],
    "Nursing": ["29-1141", "29-1171", "29-2061", "31-1131"],
    "Personal Care & Home Health": ["31-1121", "31-1122"],
    "Pharmacy": ["29-1051", "29-2052"],
    "Physicians & Surgeons": ["29-12"],
    "Production & Manufacturing": ["51-"],
    "Project Management": ["13-1082"],
    "Retail": ["41-1011", "41-2011", "41-2031"],
    "Sales": ["11-2022", "41-3091", "41-4011", "41-4012"],
    "Scientific Research & Development": ["19-1", "19-2", "19-4"],
    "Security & Public Safety": ["33-"],
    "Social Science": ["19-3"],
    "Software Development": ["15-1251", "15-1252", "15-1253", "15-1254"],
    "Therapy": ["29-1122", "29-1123", "29-1126", "29-1127", "31-2021"],
}
