"""SMOKE TEST ONLY: writes a FAKE application_train.csv with the same 122 columns as Home Credit,
so the pipeline can be tested before downloading the Kaggle data.
!!! Every number produced from this file is MEANINGLESS. Delete it before the real run. !!!
Usage: python tests/make_synthetic_data.py [n_rows] [output_csv]"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "data/raw/application_train.csv"
rng = np.random.default_rng(0)
U = lambda: rng.uniform(size=n)
pick = lambda opts, p=None: rng.choice(np.array(opts, dtype=object), n, p=p)
miss = lambda x, share: np.where(U() < share, np.nan, x)

ext = rng.uniform(0, 1, (n, 3))
age_days = rng.integers(21 * 365, 69 * 365, n)
income = rng.lognormal(11.9, .5, n)
credit = rng.lognormal(13, .6, n)
term = rng.choice([10, 12, 18, 24, 36, 48], n)
annuity = credit / term
dsr = annuity / income
logit = -2.6 - 3 * (ext.mean(1) - .5) + 1.2 * (dsr - .2) - 0.015 * (age_days / 365 - 40) + rng.normal(0, .4, n)

df = pd.DataFrame({
    "SK_ID_CURR": np.arange(100002, 100002 + n),
    "TARGET": (U() < 1 / (1 + np.exp(-logit))).astype(int),
    "NAME_CONTRACT_TYPE": pick(["Cash loans", "Revolving loans"], [.9, .1]),
    "CODE_GENDER": pick(["M", "F"]), "FLAG_OWN_CAR": pick(["Y", "N"]), "FLAG_OWN_REALTY": pick(["Y", "N"]),
    "CNT_CHILDREN": rng.integers(0, 4, n), "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit,
    "AMT_ANNUITY": annuity, "AMT_GOODS_PRICE": credit * rng.uniform(.8, 1, n),
    "NAME_TYPE_SUITE": pick(["Unaccompanied", "Family", None], [.7, .2, .1]),
    "NAME_INCOME_TYPE": pick(["Working", "Pensioner", "Commercial associate", "State servant"]),
    "NAME_EDUCATION_TYPE": pick(["Secondary / secondary special", "Higher education", "Incomplete higher"]),
    "NAME_FAMILY_STATUS": pick(["Married", "Single / not married", "Civil marriage"]),
    "NAME_HOUSING_TYPE": pick(["House / apartment", "With parents", "Rented apartment"]),
    "REGION_POPULATION_RELATIVE": rng.uniform(0, .07, n), "DAYS_BIRTH": -age_days,
    "DAYS_EMPLOYED": np.where(U() < .15, 365243, -rng.integers(0, 15000, n)),
    "DAYS_REGISTRATION": -rng.uniform(0, 20000, n), "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
    "OWN_CAR_AGE": miss(rng.integers(0, 30, n), .65),
})
for c in ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"]:
    df[c] = rng.integers(0, 2, n)
df["OCCUPATION_TYPE"] = pick(["Laborers", "Sales staff", "Core staff", "Drivers", "Managers", None])
df["CNT_FAM_MEMBERS"] = df["CNT_CHILDREN"] + rng.integers(1, 3, n)
df["REGION_RATING_CLIENT"] = rng.integers(1, 4, n)
df["REGION_RATING_CLIENT_W_CITY"] = rng.integers(1, 4, n)
df["WEEKDAY_APPR_PROCESS_START"] = pick(["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"])
df["HOUR_APPR_PROCESS_START"] = rng.integers(0, 24, n)
for c in ["REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
          "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY"]:
    df[c] = (U() < .15).astype(int)
df["ORGANIZATION_TYPE"] = pick(["Business Entity Type 3", "Self-employed", "XNA", "Other", "Medicine"])
df["EXT_SOURCE_1"] = miss(ext[:, 0], .55)
df["EXT_SOURCE_2"] = miss(ext[:, 1], .01)
df["EXT_SOURCE_3"] = miss(ext[:, 2], .2)
building = ["APARTMENTS", "BASEMENTAREA", "YEARS_BEGINEXPLUATATION", "YEARS_BUILD", "COMMONAREA", "ELEVATORS",
            "ENTRANCES", "FLOORSMAX", "FLOORSMIN", "LANDAREA", "LIVINGAPARTMENTS", "LIVINGAREA",
            "NONLIVINGAPARTMENTS", "NONLIVINGAREA"]
for suffix in ["AVG", "MODE", "MEDI"]:
    for b in building:
        df[f"{b}_{suffix}"] = miss(U(), .5)
    if suffix == "MODE":
        df["FONDKAPREMONT_MODE"] = pick(["reg oper account", "org spec account", None], [.3, .1, .6])
        df["HOUSETYPE_MODE"] = pick(["block of flats", "specific housing", None], [.45, .05, .5])
        df["TOTALAREA_MODE"] = miss(U() * .3, .48)
        df["WALLSMATERIAL_MODE"] = pick(["Panel", "Stone, brick", None], [.25, .25, .5])
        df["EMERGENCYSTATE_MODE"] = pick(["No", "Yes", None], [.5, .02, .48])
for c in ["OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE"]:
    df[c] = rng.poisson(1 if c.startswith("OBS") else .2, n)
df["DAYS_LAST_PHONE_CHANGE"] = -rng.integers(0, 4000, n)
for i in range(2, 22):
    df[f"FLAG_DOCUMENT_{i}"] = (U() < (.7 if i == 3 else .01)).astype(int)
for c in ["HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR"]:
    df[f"AMT_REQ_CREDIT_BUREAU_{c}"] = miss(rng.poisson(.3 if c != "YEAR" else 2, n), .13)

assert df.shape[1] == 122, df.shape
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
bar = "!" * 78
print(f"{bar}\n!!  WARNING: wrote {n:,} rows of SYNTHETIC (FAKE) data to {out}\n"
      f"!!  For smoke tests only. Results are MEANINGLESS. Delete this file and download the\n"
      f"!!  real application_train.csv from Kaggle before producing any reported numbers.\n{bar}")
