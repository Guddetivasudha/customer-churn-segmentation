# Customer Segmentation & Churn Prediction

![tests](https://github.com/Guddetivasudha/customer-churn-segmentation/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

This project covers who churns, why, and who to call first, for **7,043 subscribers** of a telecom service. The data is cleaned and features are built in **SQL**. Customers are grouped into behavioural segments with **K-Means**, an **XGBoost** model predicts churn, **SHAP** explains the drivers, and a retention-campaign simulation turns the scores into a targeting decision.

## Results

**Segments.** K-Means with k=5 runs on tenure, number of services, monthly spend, contract length and auto-pay. The silhouette score is 0.34, a local peak above k=3-4; k=6-8 score only marginally higher (0.36) and are harder to act on.

| Segment | Share | Avg tenure (months) | Services | Monthly $ | Churn rate |
|---|---|---|---|---|---|
| Mid-tenure, high-spend, month-to-month | 28% | 24 | 4.8 | 83 | **46%** |
| New, low-spend, month-to-month | 21% | 9 | 1.8 | 36 | 32% |
| Mid-tenure, mid-spend, month-to-month (auto-pay) | 17% | 28 | 4.5 | 74 | 31% |
| Long-tenure, high-spend, contract | 20% | 62 | 7.0 | 90 | 8% |
| Long-tenure, low-spend, contract | 14% | 47 | 1.6 | 24 | 2% |

**Churn model.** The test set is a stratified 20% hold-out of 1,409 customers.

| Model | 5-fold CV ROC-AUC | Test ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---|---|---|---|
| Logistic Regression | 0.845 | 0.846 | 0.666 | 51.9% | 77.3% |
| **XGBoost** | **0.846** | **0.847** | **0.671** | **52.6%** | **77.5%** |

On this small, mostly linear tabular dataset, XGBoost is only slightly better than a well-regularised logistic regression. I kept XGBoost because it gives exact TreeSHAP explanations. The threshold (0.28) was chosen on out-of-fold training predictions to maximise campaign value, not accuracy.

**Churn drivers (SHAP).** In order of impact:

1. Contract length (month-to-month customers churn far more)
2. Short tenure
3. Fibre-optic internet
4. Paying by electronic check
5. Higher monthly charges

Customers with no internet service churn less.

| Segments | SHAP drivers (red raises risk) |
|---|---|
| ![segments](reports/figures/segments.png) | ![shap](reports/figures/shap_drivers.png) |

**Retention campaign.** Each targeted customer is offered one free month. The simulation assumes the offer keeps 30% of the churners it reaches, and counts 12 months of revenue for each customer saved.

| Strategy (1,409 test customers, 374 churners) | Offers | Churners reached | Churn reduced | Revenue kept | Offer cost | Net value |
|---|---|---|---|---|---|---|
| **Model: risk ≥ 0.28** | 551 | 290 | **23.3%** | $78.8K | $40.6K | **$38.1K** |
| Random, same number of offers | 551 | 149 | 12.0% | $40.0K | $34.7K | $5.3K |
| Everyone | 1,409 | 374 | 30.0% | $100.1K | $89.7K | $10.4K |

Model targeting delivers **7x the net value of random targeting**. Compared with offering everyone, it costs **55% less**. The assumptions are in [`config.py`](src/churn/config.py) and can be changed and re-run.

## Method

- **SQL** ([`features.sql`](src/churn/features.sql), SQLite):
  - typing and cleaning (blank `TotalCharges` for first-month customers)
  - contract length in months and payment-method flags
  - number of services and support services
  - price increase (current bill vs lifetime average)
  - RFM-style 1-5 scores for tenure, engagement and monetary value using `NTILE`
- **Segmentation:** standardised features, K-Means with `n_init=20`, silhouette checked for k=2-8, and segments named from their centroid profile.
- **Churn model:** XGBoost (depth 3, learning rate 0.03, 400 trees) against a logistic regression baseline, with 5-fold stratified CV and a stratified hold-out.
- **Explainability:** TreeSHAP values from XGBoost (`pred_contribs`). The direction of each driver comes from the correlation between the feature's value and its SHAP value.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows PowerShell: $env:PYTHONPATH="src"
python -m churn.train     # downloads the IBM Telco CSV once; runs in under a minute
pytest -q
```

Data: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) sample dataset.

## Project layout

```
src/churn/
  features.sql   SQL cleaning + feature engineering
  data.py        download, load into SQLite, run the SQL
  train.py       segmentation, churn model, SHAP, campaign simulation
  config.py      paths and campaign assumptions
tests/           SQL features, campaign math, segment naming
reports/         metrics.json, figures
```
