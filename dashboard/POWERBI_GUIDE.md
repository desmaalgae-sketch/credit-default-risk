# Power BI guide: Credit Risk dashboard (3 pages)

Data: `dashboard/powerbi_data/` (created by `python run_all.py`, step `export_powerbi`).
The fact table holds **only the test split** with a new surrogate key `app_id` (no `SK_ID_CURR`),
so no original Kaggle row identifiers are redistributed. These CSVs and the `.pbix` are git-ignored
(see `.gitignore`): rebuild them locally from the Kaggle file; publish screenshots/GIF instead.

## 1. Load & model
Get Data → Text/CSV → load every file in `powerbi_data/`. In **Model view** create (all *1 → many*, single direction):

| Dimension (1) | Key | Fact (many) |
|---|---|---|
| `dim_band` | `band` | `fact_application[band]` |
| `dim_product` | `product_key` | `fact_application[product_key]` |
| `dim_income_type` | `income_type_key` | `fact_application[income_type_key]` |
| `dim_education` | `education_key` | `fact_application[education_key]` |
| `dim_occupation` | `occupation_key` | `fact_application[occupation_key]` |
| `dim_age_group` | `age_group_key` | `fact_application[age_group_key]` |
| `dim_dsr_band` | `dsr_band_key` | `fact_application[dsr_band_key]` |

`policy_simulation` and `assumptions` stay unrelated (reference tables).
Sort `dim_band[band]` by `band_order`. Hide all `*_key` columns from report view.

## 2. What-if parameter
Modeling → New parameter → Numeric range: name **Cutoff Score**, min 300, max 850, increment 5,
default = the min score of band D in `reports/band_cutoffs.csv`. This creates table `'Cutoff Score'`
with measure `[Cutoff Score Value]`. Applicants with `score < cut-off` are declined.

## 3. DAX measures (create in a `_Measures` table)
```DAX
Applications      = COUNTROWS ( fact_application )
Defaults          = SUM ( fact_application[default_flag] )
Default Rate      = DIVIDE ( [Defaults], [Applications] )
Exposure          = SUM ( fact_application[amt_credit] )
Expected Loss     = SUM ( fact_application[expected_loss] )
Avg PD            = AVERAGE ( fact_application[pd] )
Avg Score         = AVERAGE ( fact_application[score] )
LGD               = LOOKUPVALUE ( assumptions[value], assumptions[parameter], "LGD" )
Margin            = LOOKUPVALUE ( assumptions[value], assumptions[parameter], "MARGIN" )

Share of Defaults =
DIVIDE ( [Defaults], CALCULATE ( [Defaults], ALL ( dim_band ) ) )

-- ---------- Policy simulator (driven by the what-if slider) ----------
Approved Apps =
CALCULATE ( [Applications], fact_application[score] >= [Cutoff Score Value] )

Approval Rate =
DIVIDE ( [Approved Apps], [Applications] )

Bad Rate Approved =
DIVIDE (
    CALCULATE ( [Defaults], fact_application[score] >= [Cutoff Score Value] ),
    [Approved Apps]
)

Defaults Prevented % =
DIVIDE ( CALCULATE ( [Defaults], fact_application[score] < [Cutoff Score Value] ), [Defaults] )

Loss Avoided =
CALCULATE (
    SUM ( fact_application[amt_credit] ),
    fact_application[score] < [Cutoff Score Value],
    fact_application[default_flag] = 1
) * [LGD]

Profit Forgone =
CALCULATE (
    SUM ( fact_application[amt_credit] ),
    fact_application[score] < [Cutoff Score Value],
    fact_application[default_flag] = 0
) * [Margin]

Net Impact = [Loss Avoided] - [Profit Forgone]
```
Check: at the band-E cut-off, `Approval Rate`, `Bad Rate Approved` and `Net Impact` must match
the "Reject E" row of `policy_simulation.csv`.

## 4. Page layout
**Page 1 – Portfolio Overview**
- KPI cards: Applications, Default Rate, Exposure, Expected Loss, Avg Score.
- Column chart: Default Rate by `dim_age_group[age_group]`; bar chart: Default Rate by `dim_occupation[occupation]` (top N 10).
- Donut: Exposure by `dim_product[product]`. Slicers: product, income type, education.

**Page 2 – Risk Segmentation**
- Column (Applications) + line (Default Rate) combo by `dim_band[band]`.
- Table by band: Applications, Default Rate, Share of Defaults, Avg PD, Expected Loss.
- Matrix heatmap: rows `income_type`, columns `education`, values Default Rate (conditional formatting).
- Column chart: Default Rate by `dim_dsr_band[dsr_band]` (affordability).

**Page 3 – Policy Simulator**
- Slider: `Cutoff Score` what-if parameter.
- KPI cards: Approval Rate, Bad Rate Approved, Defaults Prevented %, Loss Avoided, Profit Forgone, Net Impact.
- Histogram: Applications by `score` (bins of 10) with a constant line at the cut-off.
- Table: `policy_simulation` (Approve all / Reject E / Reject D+E) as the static reference.

## 5. Colours
- Bands (diverging, colour-blind safe): A `#1a9850`, B `#91cf60`, C `#fee08b`, D `#fc8d59`, E `#d73027`.
- Neutral/brand: dark navy `#1f2a44` for titles, grey `#a0aec0` for gridlines, one accent blue `#2b6cb0` for
  non-risk measures. Use red only for "bad" (defaults, losses) and green only for "good" (approvals, net gain).
- Export page 1 as `reports/figures/dashboard_p1.png` and record the slider as `reports/figures/policy_simulator.gif`.
