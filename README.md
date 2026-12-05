# Credit Default Risk Prediction: from model to lending policy

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/desmaalgae-sketch/credit-default-risk/blob/main/notebooks/run_on_colab.ipynb)

> **Business question:** Which loan applicants should a consumer-finance company approve so it cuts
> credit losses **without** turning away too many good customers?

**TL;DR (fill in after running `python run_all.py`; numbers come from `reports/`)**
- Champion model ranks risk with **AUC [ISI: auc] / Gini [ISI: gini] / KS [ISI: ks]** on unseen test data.
- Risk band **E** (riskiest 20% of applicants) holds **[ISI: share_of_defaults E]%** of all defaults (`reports/band_table.csv`).
- Policy "Reject band E" lowers the bad rate from **[ISI]% → [ISI]%** at an approval rate of **[ISI]%**, preventing **[ISI]%** of defaults (`reports/policy_simulation.csv`).
- Strongest risk drivers: **[ISI: top 3 from reports/shap_importance.csv]**.

---

## 1. Business problem
Multifinance companies (motorcycle/car loans, cash loans, BNPL) make thousands of approve/decline
decisions daily. Approving a bad borrower costs principal (Loss Given Default); declining a good one
costs margin. This project builds a credit score and turns it into a **cut-off policy** that the Risk &
Credit team can read, challenge and simulate in Power BI.

## 2. Data
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk), Kaggle. Only
`application_train.csv` is used: 307,511 applications, 122 columns, target `TARGET` (1 = payment
difficulties). Home Credit is a consumer lender that also operates in Indonesia, so the product
mix (cash and point-of-sale loans to thin-file customers) is close to Indonesian multifinance.

| Dataset | Size | Features | Similarity to ID multifinance | Difficulty |
|---|---|---|---|---|
| **Home Credit Default Risk** (chosen) | 307k apps (+6 history tables) | 122 in main table | High: consumer instalment loans, income, occupation, loan/annuity | Medium-high |
| Give Me Some Credit (Kaggle) | 150k | 10 | Medium: credit-card style, no product/occupation | Low |
| Default of Credit Card Clients (UCI, Taiwan) | 30k | 23 | Low-medium: credit cards only, no income/occupation | Low |

**Not available in the main table** (honest limitations): application dates (so no true vintage/cohort
analysis), credit-card utilisation and repayment history (they live in `bureau.csv` /
`installments_payments.csv`; see Next steps). Amount currency is not stated, so money is shown in
"currency units".

## 3. Approach
```
CSV ──> SQLite (feature-engineered) ──> 10 business SQL queries ──> EDA
            │
            └─> WoE/IV selection ─> Logistic Regression (scorecard baseline)
                                 └> LightGBM (challenger) ─> SHAP
                                        │
            champion PD ─> score 300-850 ─> bands A-E ─> policy simulation + $ impact ─> Power BI
```
- **SQL layer** (`sql/`): default rate by age, income quintile, occupation, income type x education,
  product x term, debt-service ratio; top risky segments; exposure concentration; risk concentration.
  CTEs and window functions (`NTILE`, `RANK`, `DENSE_RANK`, `SUM() OVER`) are used throughout.
- **Features** (`src/features.py`): credit-to-income, **annuity-to-income (debt-service ratio)**, loan term,
  credit-to-goods (LTV proxy), income per family member, employment-to-age, external score mean/min/missing count.
- **WoE / IV** (`src/woe.py`): every feature is binned; Information Value keeps features with IV ≥ 0.02 and
  flags IV > 0.5 as possible leakage. WoE-transformed logistic regression is the industry-standard scorecard.
- **Validation**: stratified 80/20 split, 5-fold stratified CV on train. The champion is picked on CV
  AUC, not on test. The decision threshold and band cut-offs are fixed on **out-of-fold train
  predictions**, so test numbers are truly unseen.
- **Imbalance**: no SMOTE. Models are trained unweighted so PDs stay calibrated for Expected Loss, and
  imbalance is handled with a business threshold: decline the riskiest 20% (= band E; single source:
  `DECLINE_SHARE` in `src/config.py`).
- **Fairness**: `CODE_GENDER` is excluded from the model.

## 4. Results (test set)
| Model | CV AUC | Test AUC | Gini | KS | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression (WoE) | [ISI] | [ISI] | [ISI] | [ISI] | [ISI] |
| LightGBM | [ISI] | [ISI] | [ISI] | [ISI] | [ISI] |

Source: `reports/model_metrics.csv`. EXT_SOURCE dependence: `reports/ext_source_ablation.csv`
(LightGBM AUC with vs without the external scores). Plots: `reports/figures/09_roc_pr.png`, `10_shap_global.png`, `11_shap_*.png`.

### Policy simulation (`reports/policy_simulation.csv`)
| Policy | Approval rate | Bad rate (approved) | Defaults prevented | Net impact* |
|---|---|---|---|---|
| Approve all | 100% | [ISI] | 0% | 0 |
| Reject E | [ISI] | [ISI] | [ISI] | [ISI] |
| Reject D+E | [ISI] | [ISI] | [ISI] | [ISI] |

*Assumptions (`src/config.py`): EAD = loan amount, **LGD 45%**, **net margin 8%** on a good loan,
loss avoided = rejected defaulters × EAD × LGD, profit forgone = rejected good payers × loan × margin.
These numbers are illustrative, not the economics of a real lender.

## 5. Insights & recommendations
_Write 3–4 bullets from `reports/eda_summary.md`, `reports/sql_results/` and the policy table, e.g.:_
- [ISI: which segment is riskiest and by how much vs average]
- [ISI: recommended cut-off band and its trade-off]
- [ISI: affordability rule, e.g. cap debt-service ratio, if DSR bands show a clear jump]

## 6. Dashboard
![Portfolio overview](reports/figures/dashboard_p1.png)
![Policy simulator](reports/figures/policy_simulator.gif)
_Built in Power BI from `dashboard/powerbi_data/` (star schema, test split only, new `app_id` instead of
`SK_ID_CURR`). These CSVs and the `.pbix` are git-ignored because Kaggle data may not be redistributed;
run the pipeline to rebuild them. See `dashboard/POWERBI_GUIDE.md`._

## 7. How to run
### Option 1: Run in Google Colab (no local setup)
1. Join the [Home Credit competition](https://www.kaggle.com/competitions/home-credit-default-risk/rules) on Kaggle and accept its rules (otherwise the download returns error 403).
2. Open [`notebooks/run_on_colab.ipynb`](https://colab.research.google.com/github/desmaalgae-sketch/credit-default-risk/blob/main/notebooks/run_on_colab.ipynb) in Colab.
3. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` to Colab Secrets (key icon, enable notebook access), or upload `kaggle.json` when asked.
4. Runtime → Run all. The last cell downloads a zip with `reports/` and `dashboard/powerbi_data/`.

### Option 2: Run locally
```bash
git clone https://github.com/desmaalgae-sketch/credit-default-risk.git && cd credit-default-risk
python -m venv .venv && .venv\Scripts\activate        # Windows (mac/linux: source .venv/bin/activate)
pip install -r requirements.txt

# Data: accept the competition rules on Kaggle first, put kaggle.json in ~/.kaggle/, then:
kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data/raw
# (unzip if it arrives as .zip) -> data/raw/application_train.csv
# Without the CLI: download application_train.csv from the Kaggle "Data" tab into data/raw/.

python run_all.py          # about 5-15 minutes on a laptop
```
Optional smoke test without Kaggle data: `python tests/make_synthetic_data.py` creates a **fake**
file with the same columns. Delete it before the real run.

| Folder | Content |
|---|---|
| `sql/` | 10 business queries |
| `src/` | load → SQL → EDA → train → score/policy → Power BI export |
| `reports/` | data quality, EDA insights, IV table, metrics, band and policy tables, figures |
| `notebooks/` | `run_on_colab.ipynb`: full run on the real Kaggle data in Google Colab |
| `dashboard/` | Power BI guide, exported CSVs, `.pbix` |

## 8. Next steps
- Add bureau and repayment-history features (utilisation = debt / limit, payment ratio = paid / due) from `bureau.csv` and `installments_payments.csv`.
- Probability calibration check (reliability curve) and PSI monitoring for drift.
- Reject inference; segment-specific cut-offs; cost-sensitive threshold optimisation.
