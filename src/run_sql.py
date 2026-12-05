"""Step 2: run every sql/*.sql query against SQLite and save results to reports/sql_results/*.csv."""
import sqlite3
import pandas as pd
from src.config import DB_PATH, SQL_DIR, SQL_RESULTS


def main():
    SQL_RESULTS.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        for path in sorted(SQL_DIR.glob("*.sql")):
            df = pd.read_sql(path.read_text(encoding="utf-8"), con)
            out = SQL_RESULTS / f"{path.stem}.csv"
            df.to_csv(out, index=False)
            print(f"{path.name:<45} -> {out.name} ({len(df)} rows)")


if __name__ == "__main__":
    main()
