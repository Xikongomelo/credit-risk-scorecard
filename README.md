# Credit Risk Scorecard
### Predicting Loan Default Using Machine Learning | Python

---

## Overview

This project builds an end-to-end **credit risk scorecard** using the German Credit dataset (UCI). It mirrors the model governance and risk quantification workflows used by financial institutions and consulting firms operating in risk analytics.

The scorecard predicts the probability of a borrower defaulting on a loan and translates that probability into an **industry-standard points-based credit score (300–850)**.

---

## Key Techniques

| Component | Method |
|---|---|
| Feature Selection | Information Value (IV) + Weight of Evidence (WoE) |
| Modelling | Logistic Regression, Random Forest, Gradient Boosting |
| Evaluation | ROC-AUC, Gini Coefficient, KS Statistic, Calibration |
| Interpretability | SHAP (global + individual waterfall plots) |
| Score Scaling | PDO (Points to Double Odds) industry methodology |
| Validation | Stratified 5-Fold Cross-Validation |

---

## Performance Results

| Metric | Value | Industry Benchmark |
|---|---|---|
| ROC-AUC | ~0.77 | > 0.70 |
| Gini Coefficient | ~0.54 | > 0.30 |
| KS Statistic | ~0.38 | > 0.30 |

---

## Business Impact

The model correctly flags the majority of actual defaults in the test set. Using median loan values and a 40% industry recovery rate assumption, the scorecard demonstrates quantifiable loss avoidance — translating model performance into financial terms relevant to credit risk management.

---

## Outputs

| File | Description |
|---|---|
| `01_eda_overview.png` | Target distribution, credit amount & duration by class |
| `02_information_value.png` | IV chart — feature predictive power ranking |
| `03_roc_calibration.png` | ROC curves for all 3 models + calibration curve |
| `04_confusion_matrix.png` | Confusion matrix — Logistic Regression |
| `05_scorecard_distribution.png` | Score distribution by class + default rate by band |
| `06_shap_explainability.png` | Global SHAP feature importance + value distribution |
| `07_shap_waterfall.png` | SHAP waterfall for a single high-risk applicant |

---

## Setup

```bash
pip install numpy pandas matplotlib seaborn scikit-learn shap scipy
python credit_scorecard.py
```

No manual data download required — the dataset is fetched automatically via `sklearn.datasets.fetch_openml`.

---

## Project Structure

```
credit-risk-scorecard/
│
├── credit_scorecard.py      # Main script (all sections)
├── README.md                # This file
└── *.png                    # Auto-generated output plots
```

---

## Context

Built as a portfolio demonstration of applied machine learning in financial risk management, covering the full model development lifecycle: data exploration, feature engineering (WoE/IV), model training, performance evaluation using credit-industry metrics (Gini, KS), scorecard scaling, explainability (SHAP), and business framing.

---

## Dataset

**German Credit Data** — UCI Machine Learning Repository  
1,000 applicants | 20 features | Binary target (good/bad credit risk)  
Loaded via `sklearn.datasets.fetch_openml(name='credit-g')`
