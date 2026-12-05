"""Feature engineering on the raw application table (row-wise only, so no train/test leakage)."""
import numpy as np
import pandas as pd

DAYS_EMPLOYED_ANOMALY = 365243   # placeholder value in Home Credit (mostly pensioners / unemployed)


def _safe_div(a, b):
    """Division that returns NaN instead of inf when the denominator is 0 or missing."""
    b = b.replace(0, np.nan)
    return a / b


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # --- anomaly: DAYS_EMPLOYED = 365243 -> flag + set missing
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].where(df["DAYS_EMPLOYED"] != DAYS_EMPLOYED_ANOMALY)

    # --- readable time features
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25

    # --- affordability / loan structure
    df["CREDIT_TO_INCOME"] = _safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_TO_INCOME"] = _safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])  # debt-service ratio (DSR)
    df["CREDIT_TERM"] = _safe_div(df["AMT_CREDIT"], df["AMT_ANNUITY"])               # term in payment periods
    df["CREDIT_TO_GOODS"] = _safe_div(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"])       # LTV proxy
    df["INCOME_PER_PERSON"] = _safe_div(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    df["EMPLOYED_TO_AGE"] = _safe_div(df["EMPLOYED_YEARS"], df["AGE_YEARS"])

    # --- external bureau-like scores
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_MISSING"] = ext.isna().sum(axis=1)
    return df
