"""Project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "2024_Finaccess_Publicdata.dta"
PROCESSED_FILE = ROOT / "data" / "processed" / "adults.parquet"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
METRICS_FILE = ROOT / "reports" / "metrics.json"

# Official FinAccess 2024 public microdata (CBK, KNBS, FSD Kenya), Stata format.
RAW_SHA256 = "fe2d1839b2433f79541942f541c4b83822f525b38d98e50c8b40906974f70a4c"

# Segmentation uses BEHAVIOUR only (what people do with money). Who they are (age, wealth,
# county, sex...) is kept aside to describe the personas afterwards, so the segments are
# not just wealth bands in disguise.
BEHAVIOUR = {
    # products used
    "mobile_money_access": "Mobile money", "bank_usage2": "Bank account", "Mobile_bank_usage": "Mobile bank",
    "Sacco_usage": "SACCO", "chama_usage": "Chama", "Fuliza_loan": "Fuliza", "hustler_fund_loan": "Hustler Fund",
    "digital_app_loan": "Digital app loan", "Insurance_excluding_NHIF_fnl": "Private insurance",
    "NHIF": "NHIF / SHA", "NSSF": "NSSF", "Pension_excluding_NSSF": "Private pension",
    "Investment_usage": "Investments", "Loan_informal": "Informal loan (shop, friends, moneylender)",
    # money management and financial health
    "mfhi_12": "Plans how to spend money", "mfhi_23": "Keeps money aside for emergencies",
    "mfhi_33": "Saves for old age", "not_difficult": "Could find emergency funds in 30 days",
    "nfhi_13": "No debt stress", "defaulted": "Has defaulted on a loan",
    # why they save
    "saving_day_to_day_needs": "Saves for day-to-day needs", "saving_for_emergencies": "Saves for emergencies",
    "saving_for_education": "Saves for education", "saving_for_business": "Saves for business",
    "saving_for_farming": "Saves for farming",
}
# digital behaviour, built from S2__2, S3 and S7_5
DIGITAL = ["Smartphone", "Internet weekly or more", "Confident with apps"]

PROFILE_COLUMNS = {
    "A07": "cluster", "indWeight": "weight", "filt": "adult", "county": "county", "A08": "urban_rural",
    "Sex": "sex", "A18": "age", "Education": "education", "Quintiles": "wealth_quintile",
    "livelihoodcat": "livelihood", "new_fh_score": "financial_health_score", "B1N1": "worry_daily_needs",
}
WEIGHT, CLUSTER = "weight", "cluster"
K_RANGE = range(3, 11)
BOOTSTRAPS = 30
RANDOM_STATE = 42
# Short quiz to place a new customer: at most this many questions (tree depth)
QUIZ_DEPTH = 5
