"""Step 6: star schema CSVs for Power BI in dashboard/powerbi_data/.
Fact table = TEST split only, with a NEW surrogate key (no original SK_ID_CURR), because Kaggle
competition data may not be redistributed row-for-row with its identifiers."""
import numpy as np
import pandas as pd
from src.config import POWERBI_DIR, SCORED_CSV, REPORTS, BANDS, ID_COL, TARGET, LGD, MARGIN
from src.load_data import read_table


def _dim(series: pd.Series, key: str, name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Build a dimension table and return (dim, foreign-key series)."""
    vals = series.fillna("Unknown").astype(str)
    dim = pd.DataFrame({name: sorted(vals.unique())})
    dim.insert(0, key, np.arange(1, len(dim) + 1))
    return dim, vals.map(dict(zip(dim[name], dim[key])))


def main():
    POWERBI_DIR.mkdir(parents=True, exist_ok=True)
    scored = pd.read_csv(SCORED_CSV)
    test = scored[scored["split"] == "test"].drop(columns=["AMT_CREDIT"])
    attrs = read_table(f"""SELECT {ID_COL}, AMT_CREDIT, AMT_INCOME_TOTAL, AMT_ANNUITY, ANNUITY_TO_INCOME,
                           AGE_YEARS, NAME_CONTRACT_TYPE, NAME_INCOME_TYPE, NAME_EDUCATION_TYPE,
                           OCCUPATION_TYPE FROM applications""")
    f = test.merge(attrs, on=ID_COL, how="left").sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle

    f["age_group"] = pd.cut(f["AGE_YEARS"], [0, 25, 35, 45, 55, 120], right=False,
                            labels=["<25", "25-34", "35-44", "45-54", "55+"]).astype(str)
    f["dsr_band"] = pd.cut(f["ANNUITY_TO_INCOME"], [0, .1, .2, .3, .4, np.inf], right=False,
                           labels=["<10%", "10-20%", "20-30%", "30-40%", "40%+"]).astype(str)
    dims = {}
    for col, key, name, file in [("NAME_CONTRACT_TYPE", "product_key", "product", "dim_product"),
                                 ("NAME_INCOME_TYPE", "income_type_key", "income_type", "dim_income_type"),
                                 ("NAME_EDUCATION_TYPE", "education_key", "education", "dim_education"),
                                 ("OCCUPATION_TYPE", "occupation_key", "occupation", "dim_occupation"),
                                 ("age_group", "age_group_key", "age_group", "dim_age_group"),
                                 ("dsr_band", "dsr_band_key", "dsr_band", "dim_dsr_band")]:
        dims[file], f[key] = _dim(f[col], key, name)

    bt = pd.read_csv(REPORTS / "band_table.csv")
    dims["dim_band"] = pd.DataFrame({"band": BANDS, "band_order": range(1, len(BANDS) + 1)}).merge(
        bt[["band", "score_min", "score_max", "bad_rate"]], on="band", how="left")

    fact = pd.DataFrame({
        "app_id": np.arange(1, len(f) + 1),           # new surrogate key, NOT SK_ID_CURR
        "band": f["band"], "score": f["score"].astype(int), "pd": f["pd"].round(5),
        "default_flag": f[TARGET].astype(int),
        "amt_credit": f["AMT_CREDIT"].round(0), "amt_income": f["AMT_INCOME_TOTAL"].round(0),
        "amt_annuity": f["AMT_ANNUITY"].round(0), "dsr": f["ANNUITY_TO_INCOME"].round(4),
        "expected_loss": (f["pd"] * LGD * f["AMT_CREDIT"]).round(0),
        **{k: f[k] for k in ["product_key", "income_type_key", "education_key", "occupation_key",
                             "age_group_key", "dsr_band_key"]},
    })
    fact.to_csv(POWERBI_DIR / "fact_application.csv", index=False)
    for name, d in dims.items():
        d.to_csv(POWERBI_DIR / f"{name}.csv", index=False)
    pd.DataFrame({"parameter": ["LGD", "MARGIN"], "value": [LGD, MARGIN]}).to_csv(POWERBI_DIR / "assumptions.csv", index=False)
    pd.read_csv(REPORTS / "policy_simulation.csv").to_csv(POWERBI_DIR / "policy_simulation.csv", index=False)
    size_mb = sum(p.stat().st_size for p in POWERBI_DIR.glob("*.csv")) / 1e6
    print(f"Power BI star schema -> {POWERBI_DIR} (fact rows {len(fact):,}, {len(dims)} dims, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
