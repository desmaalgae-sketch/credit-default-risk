"""Step 4: stratified 80/20 split, 5-fold stratified CV on train, Logistic Regression (WoE scorecard)
vs LightGBM (no class weights, no SMOTE). Champion = best CV AUC. Saves out-of-fold train PDs and
test PDs, metrics, ROC/PR plot, SHAP explanations and the EXT_SOURCE ablation.

Leakage control: WoE bins, IV selection and every model are fitted inside each CV fold (sklearn
Pipeline + cross_val_predict) and finally on the full train split only. No imputation is fitted:
missing values are their own WoE bin (LR) or handled natively (LightGBM)."""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, average_precision_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from src.config import (NUM_FEATURES, CAT_FEATURES, EXT_SOURCE_FEATURES, TARGET, ID_COL, RANDOM_STATE,
                        TEST_SIZE, CV_FOLDS, DECLINE_SHARE, REPORTS, FIGURES, MODELS, PREDICTIONS_CSV)
from src.load_data import read_table
from src.woe import WoEEncoder, save_iv_table


# ---------------------------------------------------------------- data
def load_split():
    """Return X_train, X_test, y_train, y_test (index = SK_ID_CURR). CODE_GENDER is never loaded."""
    cols = ", ".join([ID_COL, TARGET] + NUM_FEATURES + CAT_FEATURES)
    df = read_table(f"SELECT {cols} FROM applications").set_index(ID_COL)
    for c in CAT_FEATURES:                       # category vocabulary only (labels, not statistics)
        df[c] = df[c].astype("category")
    X, y = df[NUM_FEATURES + CAT_FEATURES], df[TARGET].astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


class IVSelector(BaseEstimator, TransformerMixin):
    """Keeps raw columns whose IV (computed on the fitting data only) is >= IV_MIN; used before LightGBM."""
    def __init__(self, num_features=(), cat_features=()):
        self.num_features = num_features
        self.cat_features = cat_features

    def fit(self, X, y):
        self.enc_ = WoEEncoder(self.num_features, self.cat_features).fit(X, y)
        self.selected_ = self.enc_.selected_
        return self

    def transform(self, X):
        return X[self.selected_]


def make_models(num=NUM_FEATURES, cat=CAT_FEATURES):
    lr = Pipeline([("woe", WoEEncoder(num, cat)),
                   ("lr", LogisticRegression(max_iter=2000, C=1.0))])
    lgbm = Pipeline([("iv", IVSelector(num, cat)),
                     ("lgbm", LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31,
                                             min_child_samples=100, subsample=0.8, subsample_freq=1,
                                             colsample_bytree=0.7, reg_lambda=1.0,
                                             random_state=RANDOM_STATE, verbose=-1))])
    return {"Logistic Regression (WoE)": lr, "LightGBM": lgbm}


# ---------------------------------------------------------------- metrics
def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def oof_predict(model, X, y):
    """Out-of-fold PDs + per-fold AUC; every fold refits the whole pipeline (WoE/IV included)."""
    skf = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof, aucs = pd.Series(np.nan, index=X.index), []
    for tr, va in skf.split(X, y):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        oof.iloc[va] = m.predict_proba(X.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va], oof.iloc[va]))
    return oof, aucs


# ---------------------------------------------------------------- SHAP
def shap_explain(name, pipe, X_te, pd_te, y_te):
    pre, model = pipe[:-1], pipe[-1]
    Xs = pre.transform(X_te)
    sample = Xs.sample(min(3000, len(Xs)), random_state=RANDOM_STATE)
    if name == "LightGBM":
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, pre.transform(X_te.sample(min(1000, len(X_te)), random_state=0)))
    ex = explainer(sample)
    vals = ex.values[..., 1] if ex.values.ndim == 3 else ex.values

    imp = pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(vals).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(REPORTS / "shap_importance.csv", index=False)
    top = imp.head(20)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#2b6cb0"); ax.invert_yaxis()
    ax.set_xlabel("mean |SHAP| (log-odds)"); ax.set_title(f"Global feature importance: {name}")
    fig.tight_layout(); fig.savefig(FIGURES / "10_shap_global.png", dpi=120); plt.close(fig)

    # two example applicants from test: a high-risk defaulter and a low-risk good payer
    cases = {"high_risk": pd_te[y_te == 1].idxmax() if (y_te == 1).any() else pd_te.idxmax(),
             "low_risk": pd_te[y_te == 0].idxmin() if (y_te == 0).any() else pd_te.idxmin()}
    for tag, idx in cases.items():
        row = Xs.loc[[idx]]
        v = explainer(row).values
        v = (v[..., 1] if v.ndim == 3 else v)[0]
        contrib = pd.Series(v, index=row.columns)
        contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(12)[::-1]
        raw = X_te.loc[idx]
        labels = [f"{f} = {raw[f]:.3g}" if isinstance(raw.get(f), (int, float, np.floating)) and not pd.isna(raw[f])
                  else f"{f} = {raw.get(f)}" for f in contrib.index]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.barh(labels, contrib.values, color=["#c53030" if c > 0 else "#2b6cb0" for c in contrib.values])
        ax.axvline(0, color="k", lw=.8)
        ax.set_xlabel("SHAP contribution to log-odds of default (red = raises risk)")
        ax.set_title(f"Example applicant ({tag.replace('_', ' ')}): PD = {pd_te[idx]:.1%}, "
                     f"actual = {'default' if y_te[idx] == 1 else 'repaid'}")
        fig.tight_layout(); fig.savefig(FIGURES / f"11_shap_{tag}.png", dpi=120); plt.close(fig)
    print("SHAP top 5:", ", ".join(imp["feature"].head(5)))


# ---------------------------------------------------------------- EXT_SOURCE ablation
def ext_source_ablation(X_tr, X_te, y_tr, y_te):
    """LightGBM AUC with vs without EXT_SOURCE features (interview material: how dependent is the
    model on external bureau scores?)."""
    rows = []
    for label, drop in [("with EXT_SOURCE", []), ("without EXT_SOURCE", EXT_SOURCE_FEATURES)]:
        num = [f for f in NUM_FEATURES if f not in drop]
        pipe = make_models(num, CAT_FEATURES)["LightGBM"]
        _, aucs = oof_predict(pipe, X_tr, y_tr)
        p = pipe.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        rows.append({"variant": label, "n_candidate_features": len(num) + len(CAT_FEATURES),
                     "cv_auc_mean": np.mean(aucs), "test_auc": roc_auc_score(y_te, p),
                     "test_gini": 2 * roc_auc_score(y_te, p) - 1})
    res = pd.DataFrame(rows)
    res["test_auc_drop_vs_with"] = res["test_auc"].iloc[0] - res["test_auc"]
    res.to_csv(REPORTS / "ext_source_ablation.csv", index=False)
    print(res.round(4).to_string(index=False))


# ---------------------------------------------------------------- main
def main():
    for d in (REPORTS, FIGURES, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    X_tr, X_te, y_tr, y_te = load_split()
    print(f"Train {len(X_tr):,} / test {len(X_te):,}; default rate train {y_tr.mean():.2%}, test {y_te.mean():.2%}")

    # IV table from the train split only
    save_iv_table(WoEEncoder(NUM_FEATURES, CAT_FEATURES).fit(X_tr, y_tr), REPORTS / "iv_table.csv")

    rows, oofs, fitted, test_pd = [], {}, {}, {}
    for name, model in make_models().items():
        oof, aucs = oof_predict(model, X_tr, y_tr)
        fitted[name] = model.fit(X_tr, y_tr)                       # refit on full train
        p = pd.Series(fitted[name].predict_proba(X_te)[:, 1], index=X_te.index)
        thr = float(np.quantile(oof, 1 - DECLINE_SHARE))           # decision threshold from OOF train only
        pred = (p >= thr).astype(int)
        oofs[name], test_pd[name] = oof, p
        auc = roc_auc_score(y_te, p)
        rows.append({"model": name, "cv_auc_mean": np.mean(aucs), "cv_auc_std": np.std(aucs),
                     "oof_auc": roc_auc_score(y_tr, oof), "test_auc": auc, "test_gini": 2 * auc - 1,
                     "test_ks": ks_stat(y_te, p), "test_pr_auc": average_precision_score(y_te, p),
                     "threshold_pd_oof": thr, "test_decline_rate": pred.mean(),
                     "test_precision_at_thr": precision_score(y_te, pred, zero_division=0),
                     "test_recall_at_thr": recall_score(y_te, pred, zero_division=0)})
        print(f"{name:<28} CV AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f} | test AUC {auc:.4f}")

    metrics = pd.DataFrame(rows)
    champion = metrics.loc[metrics["cv_auc_mean"].idxmax(), "model"]   # picked on CV, never on test
    metrics["champion"] = metrics["model"] == champion
    metrics.to_csv(REPORTS / "model_metrics.csv", index=False)
    print(f"Champion (by CV AUC): {champion}")
    joblib.dump(fitted[champion], MODELS / "champion.joblib")

    # ROC + PR curves on test
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in test_pd.items():
        fpr, tpr, _ = roc_curve(y_te, p); pr, rc, _ = precision_recall_curve(y_te, p)
        a1.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
        a2.plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(y_te, p):.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=.8); a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    a2.axhline(y_te.mean(), color="k", ls="--", lw=.8, label=f"Base rate {y_te.mean():.1%}")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test)")
    a1.legend(); a2.legend(); fig.tight_layout(); fig.savefig(FIGURES / "09_roc_pr.png", dpi=120); plt.close(fig)

    # predictions for scoring: OOF on train (used to fix cut-offs), model PD on test
    pd.concat([
        pd.DataFrame({ID_COL: X_tr.index, "split": "train_oof", TARGET: y_tr.values, "pd": oofs[champion].values}),
        pd.DataFrame({ID_COL: X_te.index, "split": "test", TARGET: y_te.values, "pd": test_pd[champion].values}),
    ]).to_csv(PREDICTIONS_CSV, index=False)

    shap_explain(champion, fitted[champion], X_te, test_pd[champion], y_te)
    ext_source_ablation(X_tr, X_te, y_tr, y_te)


if __name__ == "__main__":
    main()
