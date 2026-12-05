"""Step 3: data quality report + 8 EDA figures + reports/eda_summary.md.
Every sentence in eda_summary.md is built from numbers computed here (no static text)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import REPORTS, FIGURES, TARGET, ID_COL
from src.load_data import read_table, load_raw

BLUE, RED, GREY = "#2b6cb0", "#c53030", "#a0aec0"


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=120)
    plt.close(fig)


def _rate_bar(dr: pd.DataFrame, title, xlabel, name, avg, horizontal=False):
    """Bar chart of default rate per group with the portfolio average as a reference line."""
    fig, ax = plt.subplots(figsize=(8, 4.5 if not horizontal else 6))
    colors = [RED if v > avg else BLUE for v in dr["default_rate"]]
    if horizontal:
        ax.barh(dr.index.astype(str), dr["default_rate"] * 100, color=colors)
        ax.axvline(avg * 100, color="k", ls="--", lw=1, label=f"Portfolio avg {avg:.1%}")
        ax.set_xlabel("Default rate (%)"); ax.invert_yaxis()
    else:
        ax.bar(dr.index.astype(str), dr["default_rate"] * 100, color=colors)
        ax.axhline(avg * 100, color="k", ls="--", lw=1, label=f"Portfolio avg {avg:.1%}")
        ax.set_ylabel("Default rate (%)"); ax.set_xlabel(xlabel)
    ax.set_title(title); ax.legend()
    _save(fig, name)


def group_rate(df, col):
    g = df.groupby(col, observed=True)[TARGET].agg(default_rate="mean", n="size")
    return g


def data_quality(raw: pd.DataFrame) -> list[str]:
    """Missing values, duplicates, outliers, imbalance -> reports/data_quality.md + missing_values.csv."""
    miss = raw.isna().mean().sort_values(ascending=False)
    miss.rename("missing_share").to_frame().to_csv(REPORTS / "missing_values.csv", index_label="column")
    dup_rows = int(raw.duplicated().sum())
    dup_ids = int(raw[ID_COL].duplicated().sum())
    anom = int((raw["DAYS_EMPLOYED"] == 365243).sum())
    lines = ["# Data quality report", "",
             f"- Rows: {len(raw):,}; columns: {raw.shape[1]}",
             f"- Duplicate rows: {dup_rows:,}; duplicate {ID_COL}: {dup_ids:,}",
             f"- Columns with any missing value: {(miss > 0).sum()} of {raw.shape[1]}; "
             f"with > 50% missing: {(miss > .5).sum()}",
             f"- DAYS_EMPLOYED = 365243 (anomaly placeholder): {anom:,} rows ({anom / len(raw):.1%}); "
             "set to missing and flagged as DAYS_EMPLOYED_ANOM",
             f"- Target imbalance: {raw[TARGET].mean():.2%} defaults "
             f"({int(raw[TARGET].sum()):,} of {len(raw):,})", "",
             "## Outliers (IQR rule, 1.5 x IQR)", "", "| Column | Outliers | Share | Max |", "|---|---|---|---|"]
    for c in ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "CNT_CHILDREN"]:
        x = raw[c].dropna()
        q1, q3 = x.quantile([.25, .75])
        n_out = int(((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).sum())
        lines.append(f"| {c} | {n_out:,} | {n_out / len(x):.1%} | {x.max():,.0f} |")
    lines += ["", "Outliers are kept (they are real applications); tree models and quantile WoE bins are robust to them.",
              "", "## Top 10 missing columns", "", "| Column | Missing |", "|---|---|"]
    lines += [f"| {c} | {v:.1%} |" for c, v in miss.head(10).items()]
    (REPORTS / "data_quality.md").write_text("\n".join(lines), encoding="utf-8")
    return lines


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    data_quality(raw)
    df = read_table()
    avg = df[TARGET].mean()
    insights = []

    # 01 target imbalance
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Repaid (0)", "Default (1)"], counts.values, color=[BLUE, RED])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_title("Target distribution"); ax.set_ylabel("Applications")
    _save(fig, "01_target_imbalance.png")
    insights.append(f"**01 Target:** only {avg:.2%} of applications default ({counts.get(1, 0):,} of {counts.sum():,}), "
                    f"so a model predicting 'no default' for everyone would already be {1 - avg:.1%} accurate: use AUC/Gini/KS, not accuracy.")

    # 02 age
    df["age_group"] = pd.cut(df["AGE_YEARS"], [0, 25, 35, 45, 55, 120], right=False,
                             labels=["<25", "25-34", "35-44", "45-54", "55+"])
    g = group_rate(df, "age_group")
    _rate_bar(g, "Default rate by age group", "Age", "02_default_by_age.png", avg)
    hi, lo = g["default_rate"].idxmax(), g["default_rate"].idxmin()
    insights.append(f"**02 Age:** applicants aged {hi} default at {g.loc[hi, 'default_rate']:.1%} vs "
                    f"{g.loc[lo, 'default_rate']:.1%} for {lo} ({g.loc[hi, 'default_rate'] / g.loc[lo, 'default_rate']:.1f}x).")

    # 03 income quintile
    df["income_q"] = pd.qcut(df["AMT_INCOME_TOTAL"].rank(method="first"), 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"])
    g = group_rate(df, "income_q")
    _rate_bar(g, "Default rate by income quintile", "Income quintile", "03_default_by_income_quintile.png", avg)
    insights.append(f"**03 Income:** default rate goes from {g['default_rate'].iloc[0]:.1%} in the lowest income quintile "
                    f"to {g['default_rate'].iloc[-1]:.1%} in the highest.")

    # 04 occupation
    df["occupation"] = df["OCCUPATION_TYPE"].fillna("Unknown")
    g = group_rate(df, "occupation")
    g = g[g["n"] >= 100].sort_values("default_rate", ascending=False)
    _rate_bar(g, "Default rate by occupation (n >= 100)", "", "04_default_by_occupation.png", avg, horizontal=True)
    insights.append(f"**04 Occupation:** '{g.index[0]}' is the riskiest occupation at {g['default_rate'].iloc[0]:.1%} "
                    f"({g['default_rate'].iloc[0] / avg:.1f}x the average); '{g.index[-1]}' is the safest at {g['default_rate'].iloc[-1]:.1%}.")

    # 05 DSR
    df["dsr_band"] = pd.cut(df["ANNUITY_TO_INCOME"], [0, .1, .2, .3, .4, np.inf], right=False,
                            labels=["<10%", "10-20%", "20-30%", "30-40%", "40%+"])
    g = group_rate(df, "dsr_band")
    _rate_bar(g, "Default rate by debt-service ratio (annuity / income)", "DSR", "05_default_by_dsr.png", avg)
    insights.append(f"**05 DSR:** applicants with DSR {g['default_rate'].idxmax()} have the highest default rate "
                    f"({g['default_rate'].max():.1%}); the lowest is DSR {g['default_rate'].idxmin()} ({g['default_rate'].min():.1%}).")

    # 06 external score
    fig, ax = plt.subplots(figsize=(7, 4))
    for t, c, lab in [(0, BLUE, "Repaid"), (1, RED, "Default")]:
        ax.hist(df.loc[df[TARGET] == t, "EXT_SOURCE_MEAN"].dropna(), bins=50, density=True, alpha=.55, color=c, label=lab)
    ax.set_title("External score (mean of EXT_SOURCE_1-3) by outcome"); ax.set_xlabel("EXT_SOURCE_MEAN"); ax.legend()
    _save(fig, "06_ext_source_by_target.png")
    m = df.groupby(TARGET)["EXT_SOURCE_MEAN"].median()
    abs_corr = df.select_dtypes("number").drop(columns=[TARGET, ID_COL]).corrwith(df[TARGET]).abs()
    ext_rank = int(abs_corr.rank(ascending=False, method="min")["EXT_SOURCE_MEAN"])
    insights.append(f"**06 External score:** median EXT_SOURCE_MEAN is {m.get(1, np.nan):.3f} for defaulters vs "
                    f"{m.get(0, np.nan):.3f} for good payers; it ranks #{ext_rank} of {abs_corr.notna().sum()} numeric features by absolute correlation with default.")

    # 07 missing values
    miss = raw.isna().mean().sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(miss.index, miss.values * 100, color=GREY); ax.invert_yaxis()
    ax.set_xlabel("Missing (%)"); ax.set_title("Top 20 columns by missing share")
    _save(fig, "07_missing_values.png")
    insights.append(f"**07 Missing:** {(raw.isna().mean() > .5).sum()} columns are more than 50% missing "
                    f"(worst: {miss.index[0]} at {miss.iloc[0]:.1%}); missing is treated as its own WoE bin / native LightGBM split, not imputed.")

    # 08 correlation of numeric features with target
    num = df.select_dtypes("number").drop(columns=[TARGET, ID_COL])
    corr = num.corrwith(df[TARGET]).dropna()
    top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(15)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top.index, top.values, color=[RED if v > 0 else BLUE for v in top.values]); ax.invert_yaxis()
    ax.set_xlabel("Pearson correlation with TARGET"); ax.set_title("Top 15 numeric correlations with default")
    _save(fig, "08_target_correlation.png")
    insights.append(f"**08 Correlation:** the feature most correlated with default is {top.index[0]} (r = {top.iloc[0]:+.3f}); "
                    f"the strongest protective feature (negative r) is {corr.idxmin()} (r = {corr.min():+.3f}).")

    text = ["# EDA summary (auto-generated by src/eda.py)", "",
            f"Portfolio: {len(df):,} applications, default rate {avg:.2%}. One insight per figure in `reports/figures/`:", ""]
    (REPORTS / "eda_summary.md").write_text("\n".join(text + [f"- {s}" for s in insights]) + "\n", encoding="utf-8")
    print("\n".join(insights))


if __name__ == "__main__":
    main()
