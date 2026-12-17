# CreditGuard ML

## Overview
This project builds a reproducible credit-risk ML pipeline using Python and scikit-learn on the UCI German Credit dataset to address my foundational machine learningskills gap.

Currently, this project only runs as a local Python script and does not include FastAPI serving, Docker, or CI/CD yet.

In addition, the model's recall is only 0.60 (missing 24 out of 60 bad-credit cases), so decision-threshold tuning and further bias testing is needed before real-world use.

## Setup & How to Run
```bash
python -m venv .venv
pip install -r requirements.txt
python src/train.py
```

## Key Results
- Dataset: UCI German Credit (`credit-g`, 1,000 rows; 800 train / 200 test, stratified).
- Excluded sensitive features: `personal_status`, `foreign_worker`.
- 5-Fold CV ROC-AUC: Logistic Regression = 0.7603 (+/- 0.0571); Random Forest = 0.7810 (+/- 0.0400).
- Selected model (`random_forest`) hold-out test metrics: ROC-AUC = 0.8011, Accuracy = 0.7750, Precision = 0.6316, Recall = 0.6000, F1 = 0.6154.
- Age fairness check: approval rate = 64.10% (`age < 25`, n=39) vs 73.29% (`age >= 25`, n=161); gap = 9.19%.

## Limitations & Next Steps
Currently, this project only runs as a local Python script and does not include FastAPI serving, Docker, or CI/CD yet.

In addition, the model's recall is only 0.60 (missing 24 out of 60 bad-credit cases), so decision-threshold tuning and further bias testing are needed before real-world use.- [Viết 1 câu: Hiện mới chạy script cục bộ, chưa đóng gói thành FastAPI hay Docker/CI-CD.]