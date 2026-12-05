"""Step 1: application_train.csv -> feature engineering -> SQLite (data/processed/credit.db)."""
import sqlite3
import pandas as pd
from src.config import RAW_CSV, DB_PATH, DB_TABLE, PROCESSED
from src.features import add_features


def load_raw() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} not found. Download it from Kaggle (see README §7) "
                                "or run: python tests/make_synthetic_data.py")
    return pd.read_csv(RAW_CSV)


def read_table(query: str = f"SELECT * FROM {DB_TABLE}") -> pd.DataFrame:
    """Helper used by later steps to read from the SQLite database."""
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql(query, con)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = add_features(load_raw())
    with sqlite3.connect(DB_PATH) as con:
        df.to_sql(DB_TABLE, con, if_exists="replace", index=False, chunksize=20000)
        con.execute(f"CREATE INDEX IF NOT EXISTS ix_id ON {DB_TABLE}(SK_ID_CURR)")
    print(f"Loaded {len(df):,} rows x {df.shape[1]} cols into {DB_PATH} (table '{DB_TABLE}')")


if __name__ == "__main__":
    main()
