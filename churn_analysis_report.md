# Customer Churn Analysis — Business Report

**Dataset:** 5,000 customer records | **Overall churn rate:** 17.4%

---

## 1. Data Quality Summary

The raw dataset required cleaning before modeling:

| Issue | Count | Fix Applied |
|---|---|---|
| `Age` stored as non-numeric/string | 724 | Converted to numeric, median-imputed (43.0) |
| `MonthlyCharges` containing literal `"missing"` | 250 | Converted to NaN, median-imputed (70.68) |
| `TotalCharges` negative values (data entry errors) | 29 | Set to NaN, median-imputed (2,084.46) |
| `TechSupport` missing values | 500 | Mode-imputed ("No") |

All 5,000 records were retained after cleaning — no rows were dropped.

---

## 2. Who Is Churning? Key Drivers

![Churn Distribution](01_churn_distribution.png)

![Churn Rate by Category](02_churn_by_category.png)

**The two strongest churn signals in the data:**

1. **Contract type** — Month-to-month customers churn at **21.3%**, roughly **3x** the rate of Two-year contract customers (**6.8%**). Long-term contracts are the single biggest retention lever available.
2. **Tech Support** — Customers *without* tech support churn at **19.8%** vs. **8.4%** for those with it — more than double the risk.

**Weaker / negligible signals:**
- Internet service type (DSL 17.1% vs Fiber 17.8%) — minimal difference
- Payment method — mild gradient (Credit card lowest at 15.0%, Mailed check highest at 19.6%)
- Gender — no meaningful difference (Female 16.7% vs Male 18.1%)

![Numeric Distributions by Churn](03_numeric_distributions.png)

Churned and retained customers show overlapping distributions for Monthly Charges, Tenure, and Age — none of these single variables cleanly separates the two groups on their own, which is reflected in the modeling results below.

---

## 3. Model Performance

Three models were trained with `GridSearchCV` hyperparameter tuning and 5-fold stratified cross-validation:

![Model Comparison](04_model_comparison.png)

| Model | CV AUC | Test AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.613 | **0.633** | 0.508 | 0.239 | **0.833** | 0.371 |
| Random Forest | 0.622 | 0.629 | 0.740 | 0.247 | 0.241 | 0.244 |
| Gradient Boosting | 0.624 | 0.624 | **0.826** | 0.000 | 0.000 | 0.000 |

**Best model selected: Logistic Regression** (highest Test AUC, 0.633)

![ROC Curves](05_roc_curves.png)

### Honest read on performance

An AUC of ~0.63 is **modest** — better than a coin flip, but well short of a strong predictive model (AUC 0.80+). This is an important, non-technical finding in its own right: **the available features (demographics, charges, contract/service attributes) only weakly predict who will churn.** Two things stand out:

- **Gradient Boosting collapsed to predicting "no churn" for everyone** (0% precision/recall), achieving high accuracy only because 83% of customers don't churn — a classic trap of imbalanced data. It is **not usable** for this task despite its high accuracy number.
- **Logistic Regression was selected as best** specifically because it catches **83% of actual churners** (recall), at the cost of many false alarms (only 24% precision). For a retention use case, missing fewer at-risk customers usually outweighs the cost of a few unnecessary outreach calls — so this trade-off is reasonable, but stakeholders should expect ~3 false positives for every true churner flagged.

![Confusion Matrix](06_confusion_matrix.png)
![Precision-Recall Curve](08_precision_recall.png)

---

## 4. What Actually Predicts Churn

![Feature Importance](07_feature_importance.png)

**Random Forest** ranks billing/tenure variables highest: `ChargeRatio` (spend per month of tenure), `MonthlyCharges`, `TotalCharges`, and `Tenure` together account for over half of predictive signal.

**Gradient Boosting** instead ranks `ContractType` as the dominant feature (29% importance) — consistent with the raw churn-rate gap seen in Section 2 — followed by billing variables and `TechSupport`.

Both models agree: **billing pattern + contract commitment + tech support** are doing almost all the work. Demographics (`Age`, `Gender`) and `InternetService` contribute very little.

---

## 5. Business Recommendations

1. **Push contract upgrades.** Month-to-month customers are your highest-risk segment by a wide margin (21.3% vs 6.8–8.6%). A targeted incentive (discount, free month, loyalty perk) to move month-to-month customers onto 1- or 2-year contracts is the highest-leverage retention action available in this data.

2. **Bundle or promote Tech Support proactively**, especially for month-to-month customers. The churn gap (19.8% vs 8.4%) suggests tech support is either a genuine satisfaction driver or a marker of more "sticky," higher-touch customers — either way, increasing attach rate is low-risk and likely net-positive.

3. **Treat model output as a triage signal, not a verdict.** Given the modest AUC (0.63), the model should be used to **prioritize outreach** among a broader at-risk pool (e.g., all month-to-month customers without tech support) rather than as a precise individual-level churn score. Expect roughly 1-in-4 flagged customers to actually churn.

4. **Investigate richer features before re-modeling.** The current fields explain only part of churn behavior. Usage/engagement data (support tickets, login frequency, complaint history, competitor pricing exposure, recent price changes) would likely lift AUC meaningfully above the current 0.63 ceiling.

5. **Don't deploy Gradient Boosting as-is** — its apparent 82.6% accuracy is misleading on this imbalanced dataset; it identifies zero churners and provides no retention value despite the attractive headline number.

---

## 6. Artifacts Produced

| File | Description |
|---|---|
| `01_churn_distribution.png` – `08_precision_recall.png` | Visualizations referenced above |
| `model_comparison.csv` | Full metrics table for all 3 models |
| `best_model.pkl` | Trained Logistic Regression model (production-ready) |
| `scaler.pkl` | StandardScaler fitted on training data (required for inference) |
| `label_encoders.pkl` | LabelEncoders for categorical features (required for inference) |
| `feature_columns.json` | Exact feature order expected by the model |
| `summary.json` | Machine-readable summary of all stats in this report |
