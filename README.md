# Telco Customer Churn (CM2604)

Binary churn classification with KNN, Logistic Regression and Random Forest.

## Setup
1. `pip install -r requirements.txt`
2. Download the Kaggle "Telco Customer Churn" CSV and save it as `data/telco.csv`.

## Run
    python src/eda.py
    python src/train.py
    python src/evaluate.py

Figures and tables are written to `outputs/`.
## Results

- Random Forest had the best cross-validation PR-AUC, only slightly above Logistic Regression.
- At the default threshold of 0.50 it caught 51% of churners. A threshold of 0.33, chosen on training data, raised this to 74%, with precision falling from 66% to 55%.
- Loyal senior citizens were wrongly flagged more often than others (22% against 8%). Removing gender and senior citizen status did not reduce this.

## Extra experiments

Run these after `train.py`:

    python src/threshold.py
    python src/fairness_experiment.py