"""Single source of truth for paths, assumptions and thresholds used by every module."""
from pathlib import Path

# ---------- paths ----------
ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "application_train.csv"
PROCESSED = ROOT / "data" / "processed"
DB_PATH = PROCESSED / "credit.db"
DB_TABLE = "applications"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SQL_RESULTS = REPORTS / "sql_results"
MODELS = ROOT / "models"
POWERBI_DIR = ROOT / "dashboard" / "powerbi_data"
PREDICTIONS_CSV = PROCESSED / "predictions.csv"   # OOF (train) + test PDs, written by train.py
SCORED_CSV = PROCESSED / "scored.csv"             # + score and band, written by score_policy.py

# ---------- validation ----------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# ---------- WoE / IV ----------
IV_MIN = 0.02        # keep features with IV >= 0.02
IV_LEAK = 0.5        # IV above this is flagged as possible leakage
WOE_MAX_BINS = 10    # quantile bins for numeric features
WOE_MIN_CAT_SHARE = 0.01  # categories rarer than 1% of train are grouped into "OTHER"

# ---------- business assumptions (illustrative) ----------
LGD = 0.45           # loss given default
MARGIN = 0.08        # net margin earned on a good loan

# ---------- score scale ----------
SCORE_MIN, SCORE_MAX = 300, 850
BASE_SCORE = 600     # score at BASE_ODDS (good:bad)
BASE_ODDS = 50
PDO = 20             # points to double the odds

# ---------- risk bands (share of applicants, best -> worst) ----------
# Cut-offs are fixed on OUT-OF-FOLD train scores, then applied to test.
BAND_SHARES = {"A": 0.20, "B": 0.20, "C": 0.20, "D": 0.20, "E": 0.20}
BANDS = list(BAND_SHARES)
DECLINE_SHARE = BAND_SHARES["E"]   # "decline the riskiest 20%" = band E (one source of truth)
POLICIES = {"Approve all": [], "Reject E": ["E"], "Reject D+E": ["D", "E"]}

# ---------- model features ----------
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
EXCLUDED = ["CODE_GENDER"]          # fairness: never used by the model
EXT_SOURCE_FEATURES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
                       "EXT_SOURCE_MEAN", "EXT_SOURCE_MIN", "EXT_SOURCE_MISSING"]
NUM_FEATURES = [
    "CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "REGION_POPULATION_RELATIVE", "AGE_YEARS", "EMPLOYED_YEARS", "DAYS_EMPLOYED_ANOM",
    "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "OWN_CAR_AGE", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE",
    "FLAG_PHONE", "CNT_FAM_MEMBERS", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
    "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY",
    "TOTALAREA_MODE", "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE", "DAYS_LAST_PHONE_CHANGE", "FLAG_DOCUMENT_3",
    "AMT_REQ_CREDIT_BUREAU_MON", "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR",
    # engineered (src/features.py)
    "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TERM", "CREDIT_TO_GOODS",
    "INCOME_PER_PERSON", "EMPLOYED_TO_AGE",
] + EXT_SOURCE_FEATURES
CAT_FEATURES = [
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_TYPE_SUITE", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE", "WEEKDAY_APPR_PROCESS_START", "EMERGENCYSTATE_MODE",
]
assert not set(EXCLUDED) & set(NUM_FEATURES + CAT_FEATURES)
