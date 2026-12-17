# Model Card: CreditGuard ML

## 1. Model Details
- Model type: Random Forest Classifier (200 trees, `class_weight="balanced"`, `random_state=42`) inside a `scikit-learn` Pipeline (`StandardScaler` + `OneHotEncoder`).
- Purpose: This is a small academic portfolio prototype created to practise reproducible ML evaluation and fairness auditing.

## 2. Intended & Out-of-Scope Use
- Intended use: It is intended for learning and career portfolio evidence and demonstrating responsible ML experimentation.
- Out-of-scope use: It must not be used for automated real-world lending decisions without human oversight and independent validation.

## 3. Dataset & Ethical Preprocessing
- Source: Statlog (German Credit Data), UCI Machine Learning Repository (Hofmann, 1994), 1,000 records (700 good, 300 bad).
- Excluded attributes: `personal_status` and `foreign_worker` were removed before training to reduce direct demographic bias.
- Data limitation: The dataset is from 1994 and only has 1,000 records, so it does not reflect modern credit markets or current borrower behaviour.

## 4. Quantitative Performance & Fairness Audit
- Hold-out test (n=200): ROC-AUC = 0.8011, Accuracy = 0.7750, Precision = 0.6316, Recall = 0.6000, F1 = 0.6154.
- Confusion Matrix: TN = 119, FP = 21, FN = 24, TP = 36 (40% of bad-credit cases missed at default 0.50 threshold).
- Age-group parity: `age < 25` approval rate = 64.10% (n=39) vs `age >= 25` = 73.29% (n=161), leaving a 9.19% gap.

## 5. Regulatory & Ethical Alignment
- Regulatory & Ethical Alignment: Under the EU AI Act (2024), credit scoring is a high-risk AI system requiring transparency and human oversight. Real deployment must also follow the GDPR, Vietnam Decree 13/2023/ND-CP, and the BCS Code of Conduct.