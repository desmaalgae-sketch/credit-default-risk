"""Step 5: PD -> score 300-850 -> bands A-E -> policy simulation with $ impact.
Band cut-offs are fixed on OUT-OF-FOLD train scores, then applied unchanged to the test set."""
import numpy as np
import pandas as pd
from src.config import (SCORE_MIN, SCORE_MAX, BASE_SCORE, BASE_ODDS, PDO, BAND_SHARES, BANDS, POLICIES,
                        LGD, MARGIN, TARGET, ID_COL, REPORTS, PREDICTIONS_CSV, SCORED_CSV)
from src.load_data import read_table


def pd_to_score(p):
    """Standard points-to-double-odds scaling: higher score = lower risk."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    return np.clip(np.round(offset + factor * np.log((1 - p) / p)), SCORE_MIN, SCORE_MAX)


def fit_band_cutoffs(train_scores) -> dict:
    """Lower score bound of each band from OOF train score quantiles (E = riskiest DECLINE_SHARE)."""
    cum, cuts = 0.0, {}
    for band in reversed(BANDS):                  # E, D, C, B, A (worst first)
        cuts[band] = float(np.quantile(train_scores, cum)) if cum > 0 else -np.inf
        cum += BAND_SHARES[band]
    return cuts


def assign_band(scores, cuts):
    out = np.full(len(scores), BANDS[-1], dtype=object)
    for band in reversed(BANDS):                  # higher thresholds overwrite lower ones
        out[np.asarray(scores) >= cuts[band]] = band
    return out


def band_table(df):
    g = df.groupby("band").agg(score_min=("score", "min"), score_max=("score", "max"),
                               applications=(TARGET, "size"), defaults=(TARGET, "sum"),
                               avg_pd=("pd", "mean"), exposure=("AMT_CREDIT", "sum")).reindex(BANDS)
    g["share_of_apps"] = g["applications"] / g["applications"].sum()
    g["bad_rate"] = g["defaults"] / g["applications"]
    g["share_of_defaults"] = g["defaults"] / g["defaults"].sum()
    g["cum_share_of_defaults_worst_first"] = g["share_of_defaults"][::-1].cumsum()[::-1]
    return g.reset_index()


def policy_simulation(df):
    total_def = df[TARGET].sum()
    rows = []
    for name, rejected in POLICIES.items():
        rej = df["band"].isin(rejected)
        acc = df[~rej]
        loss_avoided = (df.loc[rej & (df[TARGET] == 1), "AMT_CREDIT"] * LGD).sum()
        profit_forgone = (df.loc[rej & (df[TARGET] == 0), "AMT_CREDIT"] * MARGIN).sum()
        rows.append({"policy": name, "approval_rate": len(acc) / len(df),
                     "bad_rate_approved": acc[TARGET].mean() if len(acc) else np.nan,
                     "defaults_prevented": df.loc[rej, TARGET].sum() / total_def,
                     "good_customers_rejected": int((rej & (df[TARGET] == 0)).sum()),
                     "loss_avoided": loss_avoided, "profit_forgone": profit_forgone,
                     "net_impact": loss_avoided - profit_forgone, "lgd": LGD, "margin": MARGIN})
    return pd.DataFrame(rows)


def main():
    pred = pd.read_csv(PREDICTIONS_CSV)
    amt = read_table(f"SELECT {ID_COL}, AMT_CREDIT FROM applications")
    pred = pred.merge(amt, on=ID_COL, how="left")
    pred["score"] = pd_to_score(pred["pd"])

    cuts = fit_band_cutoffs(pred.loc[pred["split"] == "train_oof", "score"])   # fitted on OOF train only
    pred["band"] = assign_band(pred["score"], cuts)
    pd.DataFrame({"band": list(cuts), "min_score": list(cuts.values())}).to_csv(REPORTS / "band_cutoffs.csv", index=False)
    pred.to_csv(SCORED_CSV, index=False)

    test = pred[pred["split"] == "test"]
    bt = band_table(test); bt.to_csv(REPORTS / "band_table.csv", index=False)
    ps = policy_simulation(test); ps.to_csv(REPORTS / "policy_simulation.csv", index=False)
    print("Band cut-offs (min score):", {k: (round(v) if np.isfinite(v) else "-inf") for k, v in cuts.items()})
    print(bt[["band", "applications", "bad_rate", "share_of_defaults"]].round(4).to_string(index=False))
    print(ps[["policy", "approval_rate", "bad_rate_approved", "defaults_prevented", "net_impact"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
