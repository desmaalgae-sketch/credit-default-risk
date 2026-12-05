"""Weight of Evidence binning + Information Value, as an sklearn transformer.
fit() sees only the data it is given (train or a CV fold), so bins/WoE/IV never leak from test."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from src.config import IV_MIN, IV_LEAK, WOE_MAX_BINS, WOE_MIN_CAT_SHARE

MISSING, OTHER = "MISSING", "OTHER"


def iv_label(iv):
    return ("useless" if iv < 0.02 else "weak" if iv < 0.1 else "medium" if iv < 0.3
            else "strong" if iv <= IV_LEAK else "suspicious (check leakage)")


class WoEEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, num_features=(), cat_features=(), iv_min=IV_MIN, max_bins=WOE_MAX_BINS,
                 min_cat_share=WOE_MIN_CAT_SHARE):
        self.num_features = num_features
        self.cat_features = cat_features
        self.iv_min = iv_min
        self.max_bins = max_bins
        self.min_cat_share = min_cat_share

    # ---- binning: turn a raw column into bin labels
    def _bin(self, col, x: pd.Series) -> pd.Series:
        if col in self.edges_:
            edges = self.edges_[col]
            idx = np.digitize(x.to_numpy(dtype=float), edges[1:-1], right=True)
            lab = pd.Series([f"{i:02d}" for i in idx], index=x.index)
            return lab.where(x.notna(), MISSING)
        keep = self.cats_[col]
        s = x.astype(object).where(x.notna(), MISSING)
        return s.where(s.isin(keep) | (s == MISSING), OTHER)

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.edges_, self.cats_, self.woe_, rows = {}, {}, {}, []
        for col in self.num_features:
            q = np.nanquantile(X[col].to_numpy(dtype=float), np.linspace(0, 1, self.max_bins + 1))
            self.edges_[col] = np.unique(q)
        for col in self.cat_features:
            share = X[col].value_counts(normalize=True)
            self.cats_[col] = list(share[share >= self.min_cat_share].index)
        n_good, n_bad = (y == 0).sum(), (y == 1).sum()
        for col in list(self.num_features) + list(self.cat_features):
            b = self._bin(col, X[col])
            t = pd.crosstab(b, y).reindex(columns=[0, 1], fill_value=0)
            good = (t[0] + 0.5) / (n_good + 0.5)       # +0.5 smoothing avoids log(0) in empty cells
            bad = (t[1] + 0.5) / (n_bad + 0.5)
            woe = np.log(good / bad)
            iv = float(((good - bad) * woe).sum())
            self.woe_[col] = woe.to_dict()
            rows.append({"feature": col, "iv": iv, "n_bins": len(t), "strength": iv_label(iv),
                         "flag_leakage": iv > IV_LEAK, "selected": iv >= self.iv_min})
        self.iv_table_ = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
        self.selected_ = list(self.iv_table_.loc[self.iv_table_["selected"], "feature"])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {c: self._bin(c, X[c]).map(self.woe_[c]).fillna(0.0).astype(float)  # unseen bin -> WoE 0
               for c in self.selected_}
        return pd.DataFrame(out, index=X.index)

    def bin_table(self) -> pd.DataFrame:
        """Long table of every bin's WoE (useful for the scorecard appendix)."""
        return pd.DataFrame([{"feature": c, "bin": b, "woe": w} for c, d in self.woe_.items() for b, w in d.items()])


def save_iv_table(enc: WoEEncoder, path):
    enc.iv_table_.to_csv(path, index=False)
    flagged = enc.iv_table_.loc[enc.iv_table_["flag_leakage"], "feature"].tolist()
    print(f"IV table -> {path}: {len(enc.selected_)} features kept (IV >= {enc.iv_min}); "
          f"flagged IV > {IV_LEAK}: {flagged or 'none'}")


def main():
    """Standalone: fit WoE on the train split only and write reports/iv_table.csv."""
    from src.train import load_split
    from src.config import REPORTS
    X_tr, _, y_tr, _ = load_split()
    from src.config import NUM_FEATURES, CAT_FEATURES
    enc = WoEEncoder(NUM_FEATURES, CAT_FEATURES).fit(X_tr, y_tr)
    save_iv_table(enc, REPORTS / "iv_table.csv")


if __name__ == "__main__":
    main()
